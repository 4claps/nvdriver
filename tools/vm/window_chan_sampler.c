/* Sample the display window-channel PUT/GET registers (BAR0 + 0x690000 + win*0x1000, +0x0/+0x4) through sysfs
 * resource0 and print one line per change: "<CLOCK_MONOTONIC ns> win put get". Usage: window_chan_sampler <bdf> <seconds>
 * Guest-only (VFIO VM), NvDisplay boards (NVC37x+, Volta and later) only: on EVO or display-less GPUs this offset is not
 * the window-channel user area. It reads BAR0 in a tight loop on purpose, to catch sub-millisecond PUT != GET. */
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <sys/mman.h>
#include <unistd.h>

#define WIN_BASE 0x690000UL
#define WINS 4

int main(int argc, char **argv)
{
	char path[128];
	struct timespec t0, t;
	uint32_t last[WINS][2];
	volatile uint32_t *bar;
	long secs, w;
	char *end;
	int fd;

	if (argc < 3)
		return 2;
	snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/resource0", argv[1]);
	secs = strtol(argv[2], &end, 10);
	if (*argv[2] == '\0' || *end || secs <= 0 || secs > 86400) {
		fprintf(stderr, "bad duration: %s\n", argv[2]);
		return 2;
	}
	fd = open(path, O_RDONLY | O_SYNC);
	if (fd < 0) { perror(path); return 1; }
	bar = mmap(NULL, 0x700000, PROT_READ, MAP_SHARED, fd, 0);
	if (bar == MAP_FAILED) { perror("mmap"); return 1; }
	clock_gettime(CLOCK_MONOTONIC, &t0);
	for (w = 0; w < WINS; w++)
		last[w][0] = last[w][1] = 0x5a5a5a5a;
	setvbuf(stdout, NULL, _IOFBF, 1 << 16);
	for (;;) {
		clock_gettime(CLOCK_MONOTONIC, &t);
		if ((t.tv_sec - t0.tv_sec) * 1000000000LL + (t.tv_nsec - t0.tv_nsec) >= secs * 1000000000LL)
			break;
		for (w = 0; w < WINS; w++) {
			uint32_t put = bar[(WIN_BASE + w * 0x1000) / 4], get = bar[(WIN_BASE + w * 0x1000 + 4) / 4];

			if (put != last[w][0] || get != last[w][1]) {
				/* stamp right after the read, not with the loop's earlier time, which a flush stall makes stale */
				clock_gettime(CLOCK_MONOTONIC, &t);
				last[w][0] = put; last[w][1] = get;
				printf("%lld %ld %08x %08x\n",
				       (long long)t.tv_sec * 1000000000LL + t.tv_nsec, w, put, get);
				if (fflush(stdout))
					return 1;
			}
		}
	}
	return fflush(stdout) ? 1 : 0;
}
