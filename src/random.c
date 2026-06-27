#include "random.h"

#include <stdio.h>

#if defined(_WIN32) || defined(_WIN64)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <wincrypt.h>

int randombytes(unsigned char *buffer, unsigned int size)
{
	HCRYPTPROV provider = 0;

	if (!CryptAcquireContext(&provider, NULL, NULL, PROV_RSA_FULL,
							 CRYPT_VERIFYCONTEXT | CRYPT_SILENT)) {
		fprintf(stderr, "CryptAcquireContext failed\n");
		return -1;
	}

	if (!CryptGenRandom(provider, (DWORD)size, buffer)) {
		fprintf(stderr, "CryptGenRandom failed\n");
		CryptReleaseContext(provider, 0);
		return -1;
	}

	CryptReleaseContext(provider, 0);
	return 0;
}

#elif defined(__linux__) || defined(__APPLE__)
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>

int randombytes(unsigned char *buffer, unsigned int size)
{
	int fd = open("/dev/urandom", O_RDONLY);
	unsigned int offset = 0;

	if (fd < 0) {
		perror("open /dev/urandom");
		return -1;
	}

	while (offset < size) {
		ssize_t got = read(fd, buffer + offset, size - offset);
		if (got < 0) {
			if (errno == EINTR) {
				continue;
			}
			perror("read /dev/urandom");
			close(fd);
			return -1;
		}
		offset += (unsigned int)got;
	}

	close(fd);
	return 0;
}

#else
#error "Unsupported platform for randombytes"
#endif
