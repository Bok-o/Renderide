// Private to the Cloudtoid resolver in StartupHook.cs. Only the two operations
// that take a name need translation. libSystem supplies the handle operations.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <semaphore.h>
#include <string.h>

// Match hashed_macos_semaphore_name in crates/interprocess. Darwin counts the
// terminator in its 31-byte name limit. Short names already work unchanged.
static const char *queue_name(const char *name, char out[30]) {
    if (strncmp(name, "/ct.ip.", 7) != 0 || strlen(name) <= 30) return name;
    static const char alphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(name, (CC_LONG)strlen(name), hash);
    memcpy(out, "/sem_", 5);
    for (int i = 0, j = 5; i < 18; i += 3) {
        unsigned bits = (hash[i] << 16) | (hash[i + 1] << 8) | hash[i + 2];
        out[j++] = alphabet[bits >> 18];
        out[j++] = alphabet[(bits >> 12) & 63];
        out[j++] = alphabet[(bits >> 6) & 63];
        out[j++] = alphabet[bits & 63];
    }
    out[29] = 0;
    return out;
}

// Cloudtoid creates every queue with count zero. Use a native variadic call on
// both Mac architectures so the platform compiler handles argument placement.
static void *system_library;
__attribute__((constructor)) static void bind_system(void) {
    system_library = dlopen("/usr/lib/libSystem.B.dylib", RTLD_LAZY | RTLD_LOCAL);
}

sem_t *sem_open(const char *name, int flags, ...) {
    sem_t *(*open_native)(const char *, int, ...) =
        system_library ? dlsym(system_library, "sem_open") : NULL;
    if (!open_native) { errno = ENOSYS; return SEM_FAILED; }
    char buffer[30];
    return open_native(queue_name(name, buffer), flags, 0600, 0);
}

int sem_unlink(const char *name) {
    int (*unlink_native)(const char *) =
        system_library ? dlsym(system_library, "sem_unlink") : NULL;
    if (!unlink_native) { errno = ENOSYS; return -1; }
    char buffer[30];
    return unlink_native(queue_name(name, buffer));
}
