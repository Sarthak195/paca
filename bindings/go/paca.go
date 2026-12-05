// Package paca provides cgo bindings for the PACA lossless compression codec.
package paca

/*
#cgo CFLAGS: -I${SRCDIR}/../../codec
#cgo darwin LDFLAGS: -L${SRCDIR}/../../codec -lpaca -Wl,-rpath,${SRCDIR}/../../codec
#cgo linux LDFLAGS: -L${SRCDIR}/../../codec -lpaca -Wl,-rpath,${SRCDIR}/../../codec
#cgo windows LDFLAGS: -L${SRCDIR}/../../build/Release -L${SRCDIR}/../../build -L${SRCDIR}/../../codec -lpaca
#include <stdint.h>
#include <stddef.h>
#include "paca.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"unsafe"
)

const (
	MinLevel     = int(C.PACA_MIN_LEVEL)
	MaxLevel     = int(C.PACA_MAX_LEVEL)
	DefaultLevel = int(C.PACA_DEFAULT_LEVEL)
)

var (
	ErrCompress   = errors.New("paca: compression failed")
	ErrCorrupted  = errors.New("paca: invalid, truncated, or corrupted frame")
	ErrDecompress = errors.New("paca: decompression failed (CRC32C mismatch or corrupted payload)")
)

// MaxCompressedSize returns the upper bound on compressed frame size for srcLen bytes.
func MaxCompressedSize(srcLen int) int {
	if srcLen < 0 {
		return 0
	}
	return int(C.paca_max_compressed_size(C.size_t(srcLen)))
}

// DecompressedSize validates a PACA frame header and returns its exact uncompressed byte length.
func DecompressedSize(src []byte) (int, error) {
	var dummy C.uint8_t
	inPtr := &dummy
	if len(src) > 0 {
		inPtr = (*C.uint8_t)(unsafe.Pointer(&src[0]))
	}
	sz := C.paca_decompressed_size(inPtr, C.size_t(len(src)))
	if sz == C.PACA_ERROR {
		return 0, ErrCorrupted
	}
	return int(sz), nil
}

// Compress compresses src at level (1..9) and returns a PACA frame.
func Compress(src []byte, level int) ([]byte, error) {
	if level < MinLevel || level > MaxLevel {
		return nil, fmt.Errorf("paca: invalid level %d (expected %d..%d)", level, MinLevel, MaxLevel)
	}
	capSize := MaxCompressedSize(len(src))
	dst := make([]byte, capSize)

	var dummy C.uint8_t
	inPtr := &dummy
	if len(src) > 0 {
		inPtr = (*C.uint8_t)(unsafe.Pointer(&src[0]))
	}
	outPtr := (*C.uint8_t)(unsafe.Pointer(&dst[0]))

	outLen := C.paca_compress(inPtr, C.size_t(len(src)), outPtr, C.size_t(len(dst)), C.int(level))
	if outLen == 0 {
		return nil, ErrCompress
	}
	return dst[:int(outLen)], nil
}

// Decompress validates and decompresses a PACA frame, returning the exact original bytes.
func Decompress(src []byte) ([]byte, error) {
	origLen, err := DecompressedSize(src)
	if err != nil {
		return nil, err
	}
	if origLen == 0 {
		return []byte{}, nil
	}

	dst := make([]byte, origLen)
	inPtr := (*C.uint8_t)(unsafe.Pointer(&src[0]))
	outPtr := (*C.uint8_t)(unsafe.Pointer(&dst[0]))

	got := C.paca_decompress(inPtr, C.size_t(len(src)), outPtr, C.size_t(len(dst)))
	if got == C.PACA_ERROR || int(got) != origLen {
		return nil, ErrDecompress
	}
	return dst, nil
}
