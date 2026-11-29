"""
Soal 2 - Optimasi Belanja Bulanan dengan Anggaran Terbatas
Algoritma Genetika (Genetic Algorithm) untuk 0/1 Knapsack Problem

Kromosom : vektor biner x = [x1, x2, ..., xn], xi = 1 jika barang ke-i dibeli
Fitness  : total nilai manfaat; jika total harga > anggaran diberi penalti
Operator : seleksi turnamen / roulette wheel, crossover satu titik,
           mutasi bit-flip, elitisme

Cara menjalankan:
    python soal2_belanja.py                (jalankan skenario utama 15 barang)
    python soal2_belanja.py --skenario 1   (8 barang, anggaran Rp200.000)
    python soal2_belanja.py --skenario 3   (50 barang, anggaran Rp1.500.000)
"""

import argparse
import random
import time
from itertools import product

# ---------------------------------------------------------------------------
# 1. DATA
# ---------------------------------------------------------------------------
# Harga dalam rupiah, nilai manfaat skala 1-100.
# 8 barang pertama sesuai contoh pada soal; 7 barang berikutnya tambahan
# kelompok agar jumlah barang menjadi 15 sesuai soal.
BARANG_15 = [
    ("Beras",          80_000, 95),
    ("Minyak goreng",  35_000, 80),
    ("Telur",          30_000, 85),
    ("Gula",           20_000, 60),
    ("Susu",           45_000, 75),
    ("Sabun",          15_000, 50),
    ("Detergen",       25_000, 55),
    ("Mi instan",      30_000, 65),
    ("Gas LPG 3 kg",   25_000, 87),
    ("Ayam potong",    85_000, 83),
    ("Ikan segar",     60_000, 72),
    ("Sayur & bumbu",  45_000, 64),
    ("Pasta gigi",     20_000, 56),
    ("Sampo",          35_000, 54),
    ("Kopi",           40_000, 45),
]


def buat_dataset(skenario):
    """Mengembalikan (daftar_barang, anggaran) untuk skenario 1/2/3."""
    if skenario == 1:      # data kecil: 8 barang contoh soal
        return BARANG_15[:8], 200_000
    if skenario == 2:      # data sedang: 15 barang, anggaran Rp500.000
        return BARANG_15, 500_000
    if skenario == 3:      # data besar: 50 barang (15 + 35 sintetis)
        rng = random.Random(2026)
        barang = list(BARANG_15)
        for i in range(35):
            harga = rng.randrange(5_000, 120_001, 1_000)
            nilai = rng.randint(10, 100)
            barang.append((f"Barang-{i + 16}", harga, nilai))
        return barang, 1_500_000
    raise ValueError("skenario harus 1, 2, atau 3")


# ---------------------------------------------------------------------------
# 2. FUNGSI FITNESS
# ---------------------------------------------------------------------------
def total_harga_nilai(kromosom, barang):
    harga = sum(b[1] for b, x in zip(barang, kromosom) if x)
    nilai = sum(b[2] for b, x in zip(barang, kromosom) if x)
    return harga, nilai


def fitness(kromosom, barang, anggaran):
    """
    F(x) = sum(v_i * x_i)                                  jika sum(c_i x_i) <= B
    F(x) = max(0, sum(v_i * x_i) - P * kelebihan/1000)     jika melebihi anggaran
    P = total manfaat seluruh barang, sehingga kelebihan Rp1.000 saja sudah
    menghapus seluruh nilai manfaat -> solusi yang melanggar anggaran tidak
    pernah lebih unggul daripada solusi yang memenuhi anggaran.
    """
    harga, nilai = total_harga_nilai(kromosom, barang)
    if harga <= anggaran:
        return float(nilai)
    P = sum(b[2] for b in barang)
    kelebihan_ribu = (harga - anggaran) / 1_000
    return max(0.0, nilai - P * kelebihan_ribu)


# ---------------------------------------------------------------------------
# 3. OPERATOR GENETIKA
# ---------------------------------------------------------------------------
def inisialisasi(n_pop, n_gen, rng):
    return [[rng.randint(0, 1) for _ in range(n_gen)] for _ in range(n_pop)]


def seleksi_turnamen(populasi, nilai_fit, rng, k=3):
    peserta = rng.sample(range(len(populasi)), k)
    terbaik = max(peserta, key=lambda i: nilai_fit[i])
    return populasi[terbaik]


def seleksi_roulette(populasi, nilai_fit, rng):
    total = sum(nilai_fit)
    if total == 0:
        return rng.choice(populasi)
    r = rng.uniform(0, total)
    kumulatif = 0.0
    for ind, f in zip(populasi, nilai_fit):
        kumulatif += f
        if kumulatif >= r:
            return ind
    return populasi[-1]


def crossover_satu_titik(p1, p2, pc, rng):
    if rng.random() < pc and len(p1) > 1:
        titik = rng.randint(1, len(p1) - 1)
        return p1[:titik] + p2[titik:], p2[:titik] + p1[titik:]
    return p1[:], p2[:]


def mutasi_bitflip(kromosom, pm, rng):
    return [1 - g if rng.random() < pm else g for g in kromosom]


# ---------------------------------------------------------------------------
# 4. ALGORITMA GENETIKA
# ---------------------------------------------------------------------------
def algoritma_genetika(barang, anggaran, n_pop=50, n_generasi=100, pc=0.8,
                       pm=0.05, seleksi="turnamen", elitisme=2, seed=None):
    rng = random.Random(seed)
    n = len(barang)
    populasi = inisialisasi(n_pop, n, rng)
    riwayat_terbaik, riwayat_rata2 = [], []
    terbaik, fit_terbaik = None, -1.0
    gen_ditemukan = 0

    for gen in range(n_generasi):
        nilai_fit = [fitness(ind, barang, anggaran) for ind in populasi]

        # catat individu terbaik sepanjang proses
        idx = max(range(n_pop), key=lambda i: nilai_fit[i])
        if nilai_fit[idx] > fit_terbaik:
            fit_terbaik, terbaik = nilai_fit[idx], populasi[idx][:]
            gen_ditemukan = gen
        riwayat_terbaik.append(fit_terbaik)
        riwayat_rata2.append(sum(nilai_fit) / n_pop)

        # elitisme: individu terbaik langsung masuk generasi berikutnya
        urut = sorted(range(n_pop), key=lambda i: nilai_fit[i], reverse=True)
        populasi_baru = [populasi[i][:] for i in urut[:elitisme]]

        pilih = seleksi_turnamen if seleksi == "turnamen" else seleksi_roulette
        while len(populasi_baru) < n_pop:
            p1 = pilih(populasi, nilai_fit, rng)
            p2 = pilih(populasi, nilai_fit, rng)
            a1, a2 = crossover_satu_titik(p1, p2, pc, rng)
            populasi_baru.append(mutasi_bitflip(a1, pm, rng))
            if len(populasi_baru) < n_pop:
                populasi_baru.append(mutasi_bitflip(a2, pm, rng))
        populasi = populasi_baru

    return {
        "kromosom": terbaik,
        "fitness": fit_terbaik,
        "generasi_ditemukan": gen_ditemukan,
        "riwayat_terbaik": riwayat_terbaik,
        "riwayat_rata2": riwayat_rata2,
    }


# ---------------------------------------------------------------------------
# 5. METODE PEMBANDING
# ---------------------------------------------------------------------------
def manual_prioritas(barang, anggaran):
    """Cara manual: ambil barang dengan nilai manfaat tertinggi lebih dulu."""
    x = [0] * len(barang)
    sisa = anggaran
    for i in sorted(range(len(barang)), key=lambda i: -barang[i][2]):
        if barang[i][1] <= sisa:
            x[i], sisa = 1, sisa - barang[i][1]
    return x


def greedy_rasio(barang, anggaran):
    """Greedy: ambil barang dengan rasio manfaat/harga tertinggi lebih dulu."""
    x = [0] * len(barang)
    sisa = anggaran
    for i in sorted(range(len(barang)), key=lambda i: -barang[i][2] / barang[i][1]):
        if barang[i][1] <= sisa:
            x[i], sisa = 1, sisa - barang[i][1]
    return x


def optimal_dp(barang, anggaran):
    """Dynamic Programming (satuan Rp1.000) -> solusi optimal global."""
    w = [b[1] // 1_000 for b in barang]
    v = [b[2] for b in barang]
    W = anggaran // 1_000
    n = len(barang)
    dp = [[0] * (W + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for c in range(W + 1):
            dp[i][c] = dp[i - 1][c]
            if w[i - 1] <= c:
                dp[i][c] = max(dp[i][c], dp[i - 1][c - w[i - 1]] + v[i - 1])
    x, c = [0] * n, W
    for i in range(n, 0, -1):
        if dp[i][c] != dp[i - 1][c]:
            x[i - 1], c = 1, c - w[i - 1]
    return x


def brute_force(barang, anggaran):
    """Enumerasi 2^n kombinasi (hanya untuk n kecil, verifikasi)."""
    terbaik, nilai_terbaik = None, -1
    for x in product([0, 1], repeat=len(barang)):
        h, v = total_harga_nilai(x, barang)
        if h <= anggaran and v > nilai_terbaik:
            terbaik, nilai_terbaik = list(x), v
    return terbaik


# ---------------------------------------------------------------------------
# 6. TAMPILAN HASIL
# ---------------------------------------------------------------------------
def rupiah(x):
    return "Rp" + f"{x:,.0f}".replace(",", ".")


def cetak_solusi(judul, kromosom, barang, anggaran):
    harga, nilai = total_harga_nilai(kromosom, barang)
    print(f"\n{judul}")
    print("-" * 52)
    print(f"{'No':>3}  {'Barang':<16}{'Harga':>14}{'Manfaat':>10}")
    no = 1
    for b, x in zip(barang, kromosom):
        if x:
            print(f"{no:>3}  {b[0]:<16}{rupiah(b[1]):>14}{b[2]:>10}")
            no += 1
    print("-" * 52)
    print(f"     Total harga   : {rupiah(harga)} dari anggaran {rupiah(anggaran)}")
    print(f"     Sisa anggaran : {rupiah(anggaran - harga)}")
    print(f"     Total manfaat : {nilai}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skenario", type=int, default=2)
    parser.add_argument("--pop", type=int, default=50)
    parser.add_argument("--gen", type=int, default=100)
    parser.add_argument("--pc", type=float, default=0.8)
    parser.add_argument("--pm", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    a = parser.parse_args()

    barang, anggaran = buat_dataset(a.skenario)
    print("=" * 52)
    print(" OPTIMASI BELANJA BULANAN - ALGORITMA GENETIKA")
    print("=" * 52)
    print(f"Skenario {a.skenario}: {len(barang)} barang, anggaran {rupiah(anggaran)}")
    print(f"Parameter: populasi={a.pop}, generasi={a.gen}, Pc={a.pc}, Pm={a.pm}")

    t0 = time.perf_counter()
    hasil = algoritma_genetika(barang, anggaran, a.pop, a.gen, a.pc, a.pm, seed=a.seed)
    waktu = time.perf_counter() - t0

    cetak_solusi("HASIL ALGORITMA GENETIKA", hasil["kromosom"], barang, anggaran)
    print(f"     Kromosom      : {''.join(map(str, hasil['kromosom']))}")
    print(f"     Ditemukan pada generasi ke-{hasil['generasi_ditemukan']}, waktu {waktu:.3f} detik")

    print("\nPERBANDINGAN DENGAN METODE LAIN")
    print("-" * 52)
    for nama, x in [("Manual (manfaat tertinggi dulu)", manual_prioritas(barang, anggaran)),
                    ("Greedy rasio manfaat/harga", greedy_rasio(barang, anggaran)),
                    ("Optimal (Dynamic Programming)", optimal_dp(barang, anggaran)),
                    ("Algoritma Genetika", hasil["kromosom"])]:
        h, v = total_harga_nilai(x, barang)
        print(f"{nama:<34} manfaat={v:>4}  harga={rupiah(h)}")


if __name__ == "__main__":
    main()
