package paca

import (
	"bytes"
	"math/rand"
	"testing"
)

func TestRoundTripEmptyAndSingleByte(t *testing.T) {
	cases := [][]byte{{}, {0x00}, {0x42}, {0xFF}}
	for _, tc := range cases {
		for _, lvl := range []int{1, 3, 6, 9} {
			comp, err := Compress(tc, lvl)
			if err != nil {
				t.Fatalf("Compress(len=%d, level=%d) error: %v", len(tc), lvl, err)
			}
			sz, err := DecompressedSize(comp)
			if err != nil || sz != len(tc) {
				t.Fatalf("DecompressedSize=%d err=%v (want %d)", sz, err, len(tc))
			}
			dec, err := Decompress(comp)
			if err != nil {
				t.Fatalf("Decompress(len=%d, level=%d) error: %v", len(tc), lvl, err)
			}
			if !bytes.Equal(dec, tc) {
				t.Fatalf("roundtrip mismatch for len=%d level=%d", len(tc), lvl)
			}
		}
	}
}

func TestRoundTripTextAndRandom(t *testing.T) {
	text := bytes.Repeat([]byte("PACA Go cgo binding test line 0123456789\n"), 1024)
	for lvl := MinLevel; lvl <= MaxLevel; lvl++ {
		comp, err := Compress(text, lvl)
		if err != nil {
			t.Fatalf("Compress text L%d: %v", lvl, err)
		}
		if len(comp) >= len(text) {
			t.Fatalf("expected text to compress at L%d: %d >= %d", lvl, len(comp), len(text))
		}
		dec, err := Decompress(comp)
		if err != nil || !bytes.Equal(dec, text) {
			t.Fatalf("Decompress text L%d failed: err=%v", lvl, err)
		}
	}

	rng := rand.New(rand.NewSource(2026))
	rnd := make([]byte, 65537)
	rng.Read(rnd)
	comp, err := Compress(rnd, DefaultLevel)
	if err != nil {
		t.Fatalf("Compress random: %v", err)
	}
	dec, err := Decompress(comp)
	if err != nil || !bytes.Equal(dec, rnd) {
		t.Fatalf("Decompress random failed: err=%v", err)
	}
}

func TestCorruptionAndInvalidLevel(t *testing.T) {
	if _, err := Compress([]byte("abc"), 0); err == nil {
		t.Fatal("expected error for level 0")
	}
	if _, err := Compress([]byte("abc"), 10); err == nil {
		t.Fatal("expected error for level 10")
	}

	raw := bytes.Repeat([]byte("paca-go-integrity-"), 512)
	comp, err := Compress(raw, 6)
	if err != nil {
		t.Fatalf("Compress: %v", err)
	}

	if _, err := Decompress(comp[:len(comp)/2]); err == nil {
		t.Fatal("expected error on truncated frame")
	}

	badHdr := append([]byte(nil), comp...)
	badHdr[0] ^= 0x01
	if _, err := Decompress(badHdr); err == nil {
		t.Fatal("expected error on header bitflip")
	}

	badPay := append([]byte(nil), comp...)
	badPay[len(badPay)-1] ^= 0x80
	if _, err := Decompress(badPay); err == nil {
		t.Fatal("expected error on payload bitflip")
	}

	if _, err := Decompress([]byte{0xDE, 0xAD, 0xBE, 0xEF}); err == nil {
		t.Fatal("expected error on garbage input")
	}
}
