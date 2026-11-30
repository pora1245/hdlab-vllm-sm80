// SPDX-License-Identifier: Apache-2.0
// Evict read-only model checkpoint files from Linux page cache using POSIX_FADV_DONTNEED.
// Each argument may be a directory (walked recursively; directory symlinks are
// not followed, file symlinks are) or a single file. Eviction is best effort:
// unreadable entries are skipped, a missing argument is reported on stderr, and
// the exit status is non-zero only for a usage error.
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void drop_file(const char* path) {
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOCTTY | O_NONBLOCK);
    if (fd < 0) return;
    struct stat st;
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode))
        (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);
}

static void drop_dir(const char* dir) {
    DIR* d = opendir(dir);
    if (!d) return;
    struct dirent* e;
    char path[4096];
    while ((e = readdir(d)) != NULL) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        int n = snprintf(path, sizeof(path), "%s/%s", dir, e->d_name);
        if (n < 0 || (size_t)n >= sizeof(path)) {
            fprintf(stderr, "drop-model-pagecache: path too long, skipped: %s/%s\n", dir,
                    e->d_name);
            continue;
        }
        struct stat lst, st;
        if (lstat(path, &lst) != 0) continue;
        if (S_ISDIR(lst.st_mode)) {
            drop_dir(path);
        } else if (stat(path, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
            drop_file(path);
        }
    }
    closedir(d);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model_dir|file> [model_dir|file ...]\n", argv[0]);
        return 1;
    }
    for (int i = 1; i < argc; ++i) {
        struct stat st;
        if (stat(argv[i], &st) != 0) {
            fprintf(stderr, "drop-model-pagecache: %s: %s\n", argv[i], strerror(errno));
        } else if (S_ISDIR(st.st_mode)) {
            drop_dir(argv[i]);
        } else if (S_ISREG(st.st_mode) && st.st_size > 0) {
            drop_file(argv[i]);
        }
    }
    return 0;
}
