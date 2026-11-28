// SPDX-License-Identifier: Apache-2.0
// Evict read-only model checkpoint files from Linux page cache using POSIX_FADV_DONTNEED.
#define _GNU_SOURCE
#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void drop_dir(const char* dir) {
    DIR* d = opendir(dir);
    if (!d) return;
    struct dirent* e;
    char path[4096];
    while ((e = readdir(d)) != NULL) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        snprintf(path, sizeof(path), "%s/%s", dir, e->d_name);
        struct stat lst, st;
        if (lstat(path, &lst) != 0) continue;
        if (S_ISDIR(lst.st_mode)) {
            drop_dir(path);
        } else if (stat(path, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
            int fd = open(path, O_RDONLY);
            if (fd >= 0) {
                posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
                close(fd);
            }
        }
    }
    closedir(d);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model_dir> [model_dir ...]\n", argv[0]);
        return 1;
    }
    for (int i = 1; i < argc; ++i) drop_dir(argv[i]);
    return 0;
}
