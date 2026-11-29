"""
Soal 1 - Optimasi Jadwal Kuliah dan Kegiatan Mahasiswa
Algoritma Genetika (Genetic Algorithm)

Model waktu : 7 hari (Senin-Minggu) x 16 slot per hari (06.00-22.00, 1 slot = 1 jam)
Kuliah      : jadwal tetap dari KRS (tidak diubah oleh GA, menjadi slot terblokir)
Kromosom    : vektor bilangan bulat g = [g1, ..., gn]; gi = indeks waktu mulai
              sesi kegiatan ke-i di dalam daftar slot yang diizinkan (domain Di)
Fitness     : F = sum(p_i * s_i) - W_BENTROK * B - W_LUNAK * S
              p_i = prioritas, s_i = 1 jika sesi i terjadwal tanpa benturan,
              B = jumlah jam yang bentrok, S = pelanggaran batasan lunak
Operator    : seleksi turnamen / roulette, crossover uniform / satu titik,
              mutasi random resetting, elitisme

Cara menjalankan:
    python soal1_jadwal.py                 (skenario 2 / data sedang)
    python soal1_jadwal.py --skenario 3    (data besar)
"""

import argparse
import random
import time

HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
JAM_AWAL, JAM_AKHIR = 6, 22               # jam operasional 06.00-22.00
SLOT_PER_HARI = JAM_AKHIR - JAM_AWAL      # 16 slot
W_BENTROK = 2.0                           # bobot penalti per jam bentrok
W_LUNAK = 1.0                             # bobot penalti batasan lunak
BEBAN_MAKS_HARIAN = 10                    # jam kegiatan maksimal per hari


# ---------------------------------------------------------------------------
# 1. DATA
# ---------------------------------------------------------------------------
# Kuliah tetap: (nama, hari 0-6, jam mulai, durasi jam)
KULIAH_KECIL = [
    ("Analisis & Desain Algoritma", 0, 8, 3),
    ("Basis Data", 2, 8, 3),
    ("Jaringan Komputer", 3, 13, 2),
]
KULIAH_SEDANG = [
    ("Analisis & Desain Algoritma", 0, 8, 3),
    ("Pemrograman Web", 0, 13, 3),
    ("Basis Data", 1, 8, 3),
    ("Jaringan Komputer", 2, 10, 2),
    ("Statistika", 3, 8, 2),
    ("Kecerdasan Buatan", 3, 13, 3),
    ("Bahasa Inggris", 4, 8, 2),
]
KULIAH_BESAR = KULIAH_SEDANG + [
    ("Praktikum Basis Data", 1, 13, 3),
    ("Praktikum Jaringan", 2, 14, 3),
    ("Kewirausahaan", 4, 14, 2),
    ("Etika Profesi", 5, 8, 2),
]

# Kegiatan fleksibel:
# (nama, durasi jam, sesi per minggu, prioritas 1-5, jendela jam [(mulai, selesai)], hari boleh)
SEMUA_HARI = list(range(7))
SENIN_SABTU = list(range(6))
KEGIATAN_KECIL = [
    ("Mengerjakan tugas", 2, 3, 5, [(13, 22)], SEMUA_HARI),
    ("Belajar mandiri",   2, 3, 4, [(7, 22)], SEMUA_HARI),
    ("Olahraga",          1, 2, 3, [(6, 8), (16, 18)], SEMUA_HARI),
]
KEGIATAN_SEDANG = [
    ("Mengerjakan tugas", 2, 5, 5, [(13, 22)], SEMUA_HARI),
    ("Belajar mandiri",   2, 5, 4, [(7, 22)], SEMUA_HARI),
    ("Organisasi",        2, 3, 3, [(16, 21)], SENIN_SABTU),
    ("Olahraga",          1, 4, 3, [(6, 8), (16, 18)], SEMUA_HARI),
    ("Kursus bahasa",     2, 2, 2, [(15, 21)], SENIN_SABTU),
]
KEGIATAN_BESAR = [
    ("Mengerjakan tugas", 2, 6, 5, [(13, 22)], SEMUA_HARI),
    ("Belajar mandiri",   2, 6, 4, [(7, 22)], SEMUA_HARI),
    ("Kerja paruh waktu", 3, 4, 4, [(16, 22)], SEMUA_HARI),
    ("Organisasi",        2, 3, 3, [(16, 21)], SENIN_SABTU),
    ("Kursus bahasa",     2, 2, 2, [(15, 21)], SENIN_SABTU),
    ("Olahraga",          1, 5, 3, [(6, 8), (16, 18)], SEMUA_HARI),
]


def buat_dataset(skenario):
    if skenario == 1:
        return KULIAH_KECIL, KEGIATAN_KECIL
    if skenario == 2:
        return KULIAH_SEDANG, KEGIATAN_SEDANG
    if skenario == 3:
        return KULIAH_BESAR, KEGIATAN_BESAR
    raise ValueError("skenario harus 1, 2, atau 3")


class Masalah:
    """Menyimpan data yang sudah diolah: sesi, domain waktu, slot kuliah."""

    def __init__(self, kuliah, kegiatan):
        self.kuliah = kuliah
        self.sesi = []          # (nama, durasi, prioritas)
        self.domain = []        # daftar slot mulai yang boleh untuk tiap sesi
        for nama, dur, n_sesi, prio, jendela, hari_boleh in kegiatan:
            dom = []
            for h in hari_boleh:
                for (mulai, selesai) in jendela:
                    for jam in range(mulai, selesai - dur + 1):
                        dom.append(h * SLOT_PER_HARI + (jam - JAM_AWAL))
            for _ in range(n_sesi):
                self.sesi.append((nama, dur, prio))
                self.domain.append(sorted(set(dom)))
        # okupansi kuliah per slot (0/1)
        self.slot_kuliah = [0] * (7 * SLOT_PER_HARI)
        for _, h, jam, dur in kuliah:
            for k in range(dur):
                self.slot_kuliah[h * SLOT_PER_HARI + (jam - JAM_AWAL) + k] = 1
        self.fitness_maks = sum(s[2] for s in self.sesi)

    @property
    def n(self):
        return len(self.sesi)

    def slot_mulai(self, kromosom, i):
        return self.domain[i][kromosom[i]]


# ---------------------------------------------------------------------------
# 2. FUNGSI FITNESS
# ---------------------------------------------------------------------------
def evaluasi(kromosom, m):
    """Mengembalikan dict berisi fitness dan komponennya."""
    okupansi = m.slot_kuliah[:]                       # jumlah kegiatan per slot
    rentang = []
    for i in range(m.n):
        s = m.slot_mulai(kromosom, i)
        dur = m.sesi[i][1]
        rentang.append((s, s + dur))
        for t in range(s, s + dur):
            okupansi[t] += 1

    # B: jumlah jam bentrok (kelebihan isi pada tiap slot)
    bentrok = sum(o - 1 for o in okupansi if o > 1)

    # s_i: sesi terjadwal jika seluruh slotnya hanya diisi sesi itu sendiri
    terjadwal = [all(okupansi[t] == 1 for t in range(a, b)) for a, b in rentang]
    skor_prioritas = sum(m.sesi[i][2] for i in range(m.n) if terjadwal[i])

    # S: batasan lunak
    lunak = 0
    # (a) kegiatan sejenis lebih dari sekali dalam satu hari
    hitung = {}
    for i, (a, _) in enumerate(rentang):
        kunci = (m.sesi[i][0], a // SLOT_PER_HARI)
        hitung[kunci] = hitung.get(kunci, 0) + 1
    lunak += sum(c - 1 for c in hitung.values() if c > 1)
    # (b) beban harian melebihi batas jam
    for h in range(7):
        beban = sum(1 for t in range(h * SLOT_PER_HARI, (h + 1) * SLOT_PER_HARI)
                    if okupansi[t] > 0)
        lunak += max(0, beban - BEBAN_MAKS_HARIAN)

    f = skor_prioritas - W_BENTROK * bentrok - W_LUNAK * lunak
    return {"fitness": f, "bentrok": bentrok, "lunak": lunak,
            "terjadwal": sum(terjadwal), "status": terjadwal,
            "skor_prioritas": skor_prioritas}


def fitness(kromosom, m):
    return evaluasi(kromosom, m)["fitness"]


# ---------------------------------------------------------------------------
# 3. OPERATOR GENETIKA
# ---------------------------------------------------------------------------
def individu_acak(m, rng):
    return [rng.randrange(len(d)) for d in m.domain]


def seleksi_turnamen(populasi, nilai_fit, rng, k=3):
    peserta = rng.sample(range(len(populasi)), k)
    return populasi[max(peserta, key=lambda i: nilai_fit[i])]


def seleksi_roulette(populasi, nilai_fit, rng):
    # fitness bisa negatif -> digeser agar minimum = 1
    minimum = min(nilai_fit)
    bobot = [f - minimum + 1 for f in nilai_fit]
    return rng.choices(populasi, weights=bobot, k=1)[0]


def crossover_uniform(p1, p2, pc, rng):
    if rng.random() >= pc:
        return p1[:], p2[:]
    a1, a2 = [], []
    for g1, g2 in zip(p1, p2):
        if rng.random() < 0.5:
            a1.append(g1); a2.append(g2)
        else:
            a1.append(g2); a2.append(g1)
    return a1, a2


def crossover_satu_titik(p1, p2, pc, rng):
    if rng.random() >= pc or len(p1) < 2:
        return p1[:], p2[:]
    t = rng.randint(1, len(p1) - 1)
    return p1[:t] + p2[t:], p2[:t] + p1[t:]


def mutasi(kromosom, m, pm, rng):
    """Random resetting: gen diganti dengan waktu mulai acak dari domainnya."""
    return [rng.randrange(len(m.domain[i])) if rng.random() < pm else g
            for i, g in enumerate(kromosom)]


# ---------------------------------------------------------------------------
# 4. ALGORITMA GENETIKA
# ---------------------------------------------------------------------------
def algoritma_genetika(m, n_pop=50, n_generasi=200, pc=0.8, pm=0.05,
                       seleksi="turnamen", crossover="uniform", elitisme=2,
                       seed=None):
    rng = random.Random(seed)
    populasi = [individu_acak(m, rng) for _ in range(n_pop)]
    pilih = seleksi_turnamen if seleksi == "turnamen" else seleksi_roulette
    silang = crossover_uniform if crossover == "uniform" else crossover_satu_titik

    terbaik, fit_terbaik, gen_ditemukan = None, float("-inf"), 0
    riwayat_terbaik, riwayat_rata2 = [], []
    awal = None
    for gen in range(n_generasi):
        nilai_fit = [fitness(ind, m) for ind in populasi]
        if gen == 0:
            awal = {"terbaik": max(nilai_fit), "rata2": sum(nilai_fit) / n_pop}
        idx = max(range(n_pop), key=lambda i: nilai_fit[i])
        if nilai_fit[idx] > fit_terbaik:
            fit_terbaik, terbaik, gen_ditemukan = nilai_fit[idx], populasi[idx][:], gen
        riwayat_terbaik.append(fit_terbaik)
        riwayat_rata2.append(sum(nilai_fit) / n_pop)

        urut = sorted(range(n_pop), key=lambda i: nilai_fit[i], reverse=True)
        populasi_baru = [populasi[i][:] for i in urut[:elitisme]]
        while len(populasi_baru) < n_pop:
            p1 = pilih(populasi, nilai_fit, rng)
            p2 = pilih(populasi, nilai_fit, rng)
            a1, a2 = silang(p1, p2, pc, rng)
            populasi_baru.append(mutasi(a1, m, pm, rng))
            if len(populasi_baru) < n_pop:
                populasi_baru.append(mutasi(a2, m, pm, rng))
        populasi = populasi_baru

    return {"kromosom": terbaik, "fitness": fit_terbaik,
            "generasi_ditemukan": gen_ditemukan, "awal": awal,
            "riwayat_terbaik": riwayat_terbaik, "riwayat_rata2": riwayat_rata2}


# ---------------------------------------------------------------------------
# 5. METODE PEMBANDING (sebelum optimasi)
# ---------------------------------------------------------------------------
def jadwal_acak(m, rng):
    return individu_acak(m, rng)


def jadwal_manual(m):
    """
    Jadwal yang biasa disusun mahasiswa tanpa optimasi: setiap kegiatan
    ditaruh pada jam yang 'biasa' (jam paling awal di jendelanya) dan sesi
    ke-k diletakkan pada hari ke-k (Senin, Selasa, ...), tanpa memeriksa
    jadwal kuliah atau kegiatan lain.
    """
    krom, ke = [], {}
    for i, (nama, _, _) in enumerate(m.sesi):
        k = ke.get(nama, 0)
        ke[nama] = k + 1
        dom = m.domain[i]
        hari_ada = sorted({s // SLOT_PER_HARI for s in dom})
        hari = hari_ada[k % len(hari_ada)]
        kandidat = [j for j, s in enumerate(dom) if s // SLOT_PER_HARI == hari]
        krom.append(kandidat[0])
    return krom


# ---------------------------------------------------------------------------
# 6. TAMPILAN HASIL
# ---------------------------------------------------------------------------
def jam(slot_dalam_hari):
    return f"{JAM_AWAL + slot_dalam_hari:02d}.00"


def daftar_jadwal(kromosom, m):
    """Mengembalikan list (hari, mulai, selesai, nama, jenis, status)."""
    ev = evaluasi(kromosom, m)
    baris = []
    for nama, h, j, dur in m.kuliah:
        baris.append((h, j - JAM_AWAL, j - JAM_AWAL + dur, nama, "Kuliah", True))
    for i, (nama, dur, _) in enumerate(m.sesi):
        s = m.slot_mulai(kromosom, i)
        h, t = divmod(s, SLOT_PER_HARI)
        baris.append((h, t, t + dur, nama, "Kegiatan", ev["status"][i]))
    return sorted(baris)


def cetak_jadwal(kromosom, m):
    ev = evaluasi(kromosom, m)
    hari_lalu = None
    for h, a, b, nama, jenis, ok in daftar_jadwal(kromosom, m):
        if h != hari_lalu:
            print(f"\n{HARI[h]}")
            hari_lalu = h
        tanda = "" if ok else "  <-- BENTROK"
        print(f"  {jam(a)}-{jam(b)}  [{jenis:<8}] {nama}{tanda}")
    print("\n" + "-" * 56)
    print(f"Sesi kegiatan terjadwal : {ev['terjadwal']} dari {m.n}")
    print(f"Jam bentrok             : {ev['bentrok']}")
    print(f"Pelanggaran lunak       : {ev['lunak']}")
    print(f"Fitness                 : {ev['fitness']:.1f} (maksimum {m.fitness_maks})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skenario", type=int, default=2)
    ap.add_argument("--pop", type=int, default=50)
    ap.add_argument("--gen", type=int, default=200)
    ap.add_argument("--pc", type=float, default=0.8)
    ap.add_argument("--pm", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    m = Masalah(*buat_dataset(a.skenario))
    print("=" * 56)
    print(" OPTIMASI JADWAL MINGGUAN MAHASISWA - ALGORITMA GENETIKA")
    print("=" * 56)
    print(f"Skenario {a.skenario}: {len(m.kuliah)} kuliah tetap, {m.n} sesi kegiatan")
    print(f"Parameter: populasi={a.pop}, generasi={a.gen}, Pc={a.pc}, Pm={a.pm}")

    manual = evaluasi(jadwal_manual(m), m)
    print(f"\nJadwal manual (sebelum optimasi): fitness={manual['fitness']:.1f}, "
          f"terjadwal={manual['terjadwal']}/{m.n}, bentrok={manual['bentrok']} jam")

    t0 = time.perf_counter()
    hasil = algoritma_genetika(m, a.pop, a.gen, a.pc, a.pm, seed=a.seed)
    waktu = time.perf_counter() - t0
    print(f"Populasi awal GA: fitness terbaik={hasil['awal']['terbaik']:.1f}, "
          f"rata-rata={hasil['awal']['rata2']:.1f}")
    print(f"\nJADWAL TERBAIK (generasi ke-{hasil['generasi_ditemukan']}, {waktu:.2f} detik)")
    cetak_jadwal(hasil["kromosom"], m)
    print(f"Kromosom                : {hasil['kromosom']}")


if __name__ == "__main__":
    main()
