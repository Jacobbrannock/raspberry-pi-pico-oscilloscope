/*
 * Pico oscilloscope acquisition firmware (RP2040, Pico SDK)
 *
 *   ADC (free running, hardware paced) -> ADC FIFO -> DMA -> pool of blocks -> USB
 *
 * Two DMA channels are chained to each other, so when one block is full the
 * other channel starts in hardware, with no software involved. The interrupt
 * only has to tell the finished channel where to write NEXT TIME, and it has
 * one whole block period to do that.
 *
 * Commands from the PC (text lines):  START <rate_hz> <stream_id>    STOP
 * Data to the PC: binary packets, layout below (little endian).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "pico/stdlib.h"
#include "pico/stdio/driver.h"
#include "pico/stdio_usb.h"
#include "hardware/adc.h"
#include "hardware/dma.h"
#include "hardware/irq.h"
#include "hardware/sync.h"

#define ADC_PIN          26
#define ADC_CLOCK_HZ     48000000u
#define MIN_RATE_HZ      1000u
#define MAX_RATE_HZ      100000u
#define DEFAULT_RATE_HZ  25000u

#define BLOCK_SAMPLES    1024u                 /* one block = one packet        */
#define BLOCK_BYTES      (BLOCK_SAMPLES * 2u)
#define BLOCK_RING_BITS  11                    /* 2^11 = BLOCK_BYTES            */
#define NUM_BLOCKS       64u                   /* 128 KB of buffering           */

#define VERSION          1
#define TYPE_DATA        0
#define TYPE_END         1
#define FLAG_ADC_OVERFLOW 0x0001               /* ADC FIFO overflowed: timing broken */
#define FLAG_DMA_LATE     0x0002               /* DMA interrupt too late: stopped    */
#define FLAG_DROPPED      0x0004               /* at least one block was discarded   */

typedef struct __attribute__((packed)) {
    uint8_t  magic[4];        /* A5 5A C3 3C                                    */
    uint8_t  version;
    uint8_t  type;
    uint16_t flags;
    uint32_t stream_id;       /* echoed from START                              */
    uint32_t seq;             /* block number; END: number of blocks acquired   */
    uint64_t first_sample;    /* index of first sample since START              */
    uint64_t end_us;          /* Pico time since START when the block completed */
    uint32_t cycles;          /* 48 MHz clock cycles per sample                 */
    uint32_t dropped;         /* blocks discarded so far because pool was full  */
    uint16_t count;           /* samples that follow                            */
    uint16_t reserved;
} header_t;                   /* 44 bytes; then count*2 bytes; then CRC32       */

/* Aligned to the block size so the DMA address "ring" can never leave a block. */
static uint16_t pool[NUM_BLOCKS][BLOCK_SAMPLES] __attribute__((aligned(BLOCK_BYTES)));
static uint16_t scratch[BLOCK_SAMPLES] __attribute__((aligned(BLOCK_BYTES)));  /* discard target */

static struct { uint32_t seq; uint64_t end_us; } meta[NUM_BLOCKS];

/* head: pool blocks handed to DMA, done: filled, tail: sent. All only count up. */
static volatile uint32_t head, done, tail;
static volatile uint32_t completed;           /* all finished blocks, incl. discarded */
static volatile uint32_t dropped;
static volatile uint16_t flags;
static uint32_t next_seq;
static int      ch[2];
static int      ch_slot[2];                   /* pool index, or -1 = scratch */
static uint32_t ch_seq[2];
static int      next_ch;                      /* channel that should finish next */
static uint64_t start_us;
static uint32_t cycles_per_sample, stream_id;
static bool     running;

static uint32_t crc_table[256];

static void crc_init(void) {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        crc_table[i] = c;
    }
}

/* Same CRC-32 as Python's zlib.crc32 */
static uint32_t crc32_update(uint32_t crc, const void *data, size_t len) {
    const uint8_t *p = data;
    while (len--) crc = crc_table[(crc ^ *p++) & 0xFF] ^ (crc >> 8);
    return crc;
}

/* Give DMA channel c its next destination (does not start it). */
static void arm_channel(int c) {
    uint16_t *dest = scratch;
    if (head - tail < NUM_BLOCKS) {
        ch_slot[c] = (int)(head % NUM_BLOCKS);
        dest = pool[ch_slot[c]];
        head++;
    } else {
        ch_slot[c] = -1;                      /* pool full: this block will be lost */
    }
    ch_seq[c] = next_seq++;                   /* lost blocks still use up a number  */
    dma_channel_set_write_addr(ch[c], dest, false);
}

static void dma_irq(void) {
    while (dma_channel_get_irq0_status(ch[next_ch])) {
        int c = next_ch;
        dma_channel_acknowledge_irq0(ch[c]);

        int slot = ch_slot[c];
        uint32_t seq = ch_seq[c];
        /* On time means: the OTHER channel has not finished yet. If it has, it has
         * already restarted this one, possibly more than once. */
        bool late = dma_channel_get_irq0_status(ch[c ^ 1]) || dma_channel_is_busy(ch[c]);
        if (!late) {
            arm_channel(c);
            /* check again in case that happened while we were re-arming */
            late = dma_channel_get_irq0_status(ch[c ^ 1]) || dma_channel_is_busy(ch[c]);
        }
        if (late) {
            /* This block may have been partly overwritten, so never send it. */
            flags |= FLAG_DMA_LATE;
            dma_channel_set_irq0_enabled(ch[0], false);
            dma_channel_set_irq0_enabled(ch[1], false);
            adc_run(false);
            return;
        }

        if (slot >= 0) {
            meta[slot].seq = seq;
            meta[slot].end_us = time_us_64() - start_us;
            __dmb();
            done++;
        } else {
            dropped++;
            flags |= FLAG_DROPPED;
        }
        completed++;
        next_ch ^= 1;
    }
    if (adc_hw->fcs & ADC_FCS_OVER_BITS) flags |= FLAG_ADC_OVERFLOW;
}

static void stop_acquisition(void) {
    adc_run(false);
    for (int c = 0; c < 2; c++) {
        dma_channel_set_irq0_enabled(ch[c], false);
        hw_clear_bits(&dma_hw->ch[ch[c]].al1_ctrl, DMA_CH0_CTRL_TRIG_EN_BITS);
    }
    for (int c = 0; c < 2; c++) {
        dma_channel_abort(ch[c]);
        dma_channel_acknowledge_irq0(ch[c]);
    }
    adc_fifo_drain();
    running = false;
}

static void start_acquisition(uint32_t rate, uint32_t id) {
    if (running) stop_acquisition();
    if (rate < MIN_RATE_HZ) rate = MIN_RATE_HZ;
    if (rate > MAX_RATE_HZ) rate = MAX_RATE_HZ;

    /* Whole number of ADC clock cycles per sample = perfectly even spacing. */
    cycles_per_sample = (ADC_CLOCK_HZ + rate / 2) / rate;
    stream_id = id;
    head = done = tail = completed = dropped = next_seq = 0;
    flags = 0;
    next_ch = 0;

    adc_run(false);
    adc_set_clkdiv((float)(cycles_per_sample - 1));     /* period = 1 + divider */
    /* FIFO on, DMA request on every sample, error bit in bit 15, keep all 12 bits */
    adc_fifo_setup(true, true, 1, true, false);
    adc_fifo_drain();
    hw_set_bits(&adc_hw->fcs, ADC_FCS_OVER_BITS | ADC_FCS_UNDER_BITS);  /* clear */

    for (int c = 0; c < 2; c++) {
        dma_channel_config cfg = dma_channel_get_default_config(ch[c]);
        channel_config_set_transfer_data_size(&cfg, DMA_SIZE_16);
        channel_config_set_read_increment(&cfg, false);
        channel_config_set_write_increment(&cfg, true);
        channel_config_set_ring(&cfg, true, BLOCK_RING_BITS);
        channel_config_set_dreq(&cfg, DREQ_ADC);
        channel_config_set_chain_to(&cfg, ch[c ^ 1]);
        dma_channel_configure(ch[c], &cfg, scratch, &adc_hw->fifo, BLOCK_SAMPLES, false);
        arm_channel(c);
        dma_channel_acknowledge_irq0(ch[c]);
        dma_channel_set_irq0_enabled(ch[c], true);
    }
    dma_channel_start(ch[0]);
    start_us = time_us_64();
    running = true;
    adc_run(true);
}

static void usb_write(const void *data, int len) {
    /* Raw bytes, no newline translation. If the PC stops reading for too long the
     * SDK discards bytes; the PC detects that through the CRC and sequence number. */
    stdio_usb.out_chars((const char *)data, len);
}

static void send_packet(uint8_t type, uint32_t seq, uint64_t end_us,
                        const uint16_t *samples, uint16_t count) {
    header_t h = {
        .magic = {0xA5, 0x5A, 0xC3, 0x3C}, .version = VERSION, .type = type,
        .flags = flags, .stream_id = stream_id, .seq = seq,
        .first_sample = (uint64_t)seq * BLOCK_SAMPLES, .end_us = end_us,
        .cycles = cycles_per_sample, .dropped = dropped, .count = count,
    };
    uint32_t crc = crc32_update(0xFFFFFFFFu, &h, sizeof h);
    crc = crc32_update(crc, samples, count * 2u) ^ 0xFFFFFFFFu;
    usb_write(&h, sizeof h);
    if (count) usb_write(samples, count * 2);
    usb_write(&crc, sizeof crc);
}

/* Send the oldest filled block, if there is one. */
static bool send_one_block(void) {
    if (tail == done) return false;
    __dmb();
    uint32_t slot = tail % NUM_BLOCKS;
    send_packet(TYPE_DATA, meta[slot].seq, meta[slot].end_us, pool[slot], BLOCK_SAMPLES);
    __dmb();
    tail++;                                   /* only now may DMA reuse this block */
    return true;
}

/* Stop sampling, send what is still buffered, then an END packet.
 * The partly filled block that was being captured is discarded. */
static void finish_stream(void) {
    stop_acquisition();
    while (send_one_block()) {}
    send_packet(TYPE_END, completed, time_us_64() - start_us, NULL, 0);
}

static void handle_command(char *line) {
    if (strncmp(line, "START", 5) == 0) {
        char *p = line + 5;
        uint32_t rate = strtoul(p, &p, 10);
        uint32_t id = strtoul(p, &p, 10);
        start_acquisition(rate ? rate : DEFAULT_RATE_HZ, id);
    } else if (strcmp(line, "STOP") == 0 && running) {
        finish_stream();
    }
}

static void poll_commands(void) {
    static char line[40];
    static unsigned len;
    int c;
    while ((c = getchar_timeout_us(0)) >= 0) {
        if (c == '\n' || c == '\r') {
            line[len] = 0;
            len = 0;
            handle_command(line);
        } else if (len < sizeof line - 1) {
            line[len++] = (char)c;
        }
    }
}

int main(void) {
    stdio_init_all();
    crc_init();

    /* Pico board only: GP23 high puts the 3.3 V regulator in PWM mode (less ADC noise). */
    gpio_init(23);
    gpio_set_dir(23, GPIO_OUT);
    gpio_put(23, 1);

    adc_init();
    adc_gpio_init(ADC_PIN);
    adc_select_input(ADC_PIN - 26);

    ch[0] = dma_claim_unused_channel(true);
    ch[1] = dma_claim_unused_channel(true);
    irq_set_exclusive_handler(DMA_IRQ_0, dma_irq);
    irq_set_priority(DMA_IRQ_0, 0);           /* highest: ahead of USB */
    irq_set_enabled(DMA_IRQ_0, true);

    while (true) {
        poll_commands();
        if (!running) continue;
        if (!stdio_usb_connected()) {         /* PC closed the port */
            stop_acquisition();
        } else if (flags & FLAG_DMA_LATE) {   /* data can't be trusted any more */
            finish_stream();
        } else {
            send_one_block();
        }
    }
}
