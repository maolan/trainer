#include <sys/soundcard.h>
#include <sys/ioctl.h>
#include <errno.h>

int trainer_configure(int fd, int rate, int period, int input) {
    oss_audioinfo info = {.dev = -1};
    if (ioctl(fd, SNDCTL_AUDIOINFO, &info) < 0) return -1;
    int channels = info.max_channels;
    int format = AFMT_S32_LE, hz = rate;
    if (ioctl(fd, SNDCTL_DSP_SETFMT, &format) < 0 ||
        ioctl(fd, SNDCTL_DSP_CHANNELS, &channels) < 0 ||
        ioctl(fd, SNDCTL_DSP_SPEED, &hz) < 0) return -1;
    if (channels < 1 || channels > 128 || hz != rate || format != AFMT_S32_LE) {
        errno = EINVAL;
        return -1;
    }
    int bytes = period * channels * 4;
    int exponent = 0;
    while ((1 << exponent) < bytes) exponent++;
    int fragment = (2 << 16) | exponent;
    audio_buf_info buffer;
    if (ioctl(fd, SNDCTL_DSP_SETFRAGMENT, &fragment) < 0 ||
        ioctl(fd, input ? SNDCTL_DSP_GETISPACE : SNDCTL_DSP_GETOSPACE, &buffer) < 0) return -1;
    if (buffer.fragsize != bytes || buffer.fragstotal != 2) {
        errno = EINVAL;
        return -1;
    }
    return channels;
}
