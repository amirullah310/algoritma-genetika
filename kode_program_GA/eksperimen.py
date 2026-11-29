"""
Eksperimen pengujian untuk Soal 1 (jadwal) dan Soal 2 (belanja).
Menghasilkan tabel (hasil/eksperimen.json, file CSV) dan grafik (folder gambar/).

    python eksperimen.py
"""

import json
import os
import statistics as st
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import soal1_jadwal as S1
import soal2_belanja as S2

os.makedirs("hasil", exist_ok=True)
os.makedirs("gambar", exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 10, "figure.dpi": 150})

N_ULANG = 10        # pengulangan per konfigurasi
N_ULANG_PANJANG = 30
HASIL = {"soal1": {}, "soal2": {}}


def ringkas(nilai):
    return {"rata2": round(st.mean(nilai), 2), "terbaik": max(nilai),
            "terburuk": min(nilai),
            "std": round(st.pstdev(nilai), 2) if len(nilai) > 1 else 0.0}


# ===========================================================================
# SOAL 1 - PENJADWALAN
# ===========================================================================
def jalan_s1(m, n, **kw):
    out = []
    for seed in range(n):
        t0 = time.perf_counter()
        r = S1.algoritma_genetika(m, seed=seed, **kw)
        r["waktu"] = time.perf_counter() - t0
        r["ev"] = S1.evaluasi(r["kromosom"], m)
        out.append(r)
    return out


def ringkas_s1(runs, target=None):
    f = [r["fitness"] for r in runs]
    d = ringkas(f)
    d["terjadwal_rata2"] = round(st.mean(r["ev"]["terjadwal"] for r in runs), 2)
    d["bentrok_rata2"] = round(st.mean(r["ev"]["bentrok"] for r in runs), 2)
    d["lunak_rata2"] = round(st.mean(r["ev"]["lunak"] for r in runs), 2)
    d["generasi_rata2"] = round(st.mean(r["generasi_ditemukan"] for r in runs), 1)
    d["waktu_rata2"] = round(st.mean(r["waktu"] for r in runs), 3)
    if target is not None:
        d["capai_target"] = sum(1 for x in f if x >= target)
    return d


def eksperimen_soal1():
    print("== SOAL 1 ==")
    R = HASIL["soal1"]
    masalah = {k: S1.Masalah(*S1.buat_dataset(k)) for k in (1, 2, 3)}

    # nilai terbaik yang diketahui (best-known) dari run panjang
    best_known = {}
    for k, m in masalah.items():
        runs = jalan_s1(m, 5, n_pop=200, n_generasi=600)
        best_known[k] = max(r["fitness"] for r in runs)
    R["best_known"] = best_known
    print("best known", best_known)

    # E1: tiga skenario data
    R["skenario"] = {}
    for k, m in masalah.items():
        runs = jalan_s1(m, N_ULANG)
        manual = S1.evaluasi(S1.jadwal_manual(m), m)
        d = ringkas_s1(runs, best_known[k])
        d.update({"n_sesi": m.n, "n_kuliah": len(m.kuliah), "f_maks": m.fitness_maks,
                  "manual_fitness": manual["fitness"], "manual_terjadwal": manual["terjadwal"],
                  "manual_bentrok": manual["bentrok"], "manual_lunak": manual["lunak"],
                  "awal_terbaik_rata2": round(st.mean(r["awal"]["terbaik"] for r in runs), 2),
                  "awal_rata2": round(st.mean(r["awal"]["rata2"] for r in runs), 2),
                  "ruang_solusi": 1})
        ruang = 1
        for dom in m.domain:
            ruang *= len(dom)
        d["ruang_solusi"] = f"{ruang:.2e}"
        R["skenario"][k] = d
        print("skenario", k, d)

    m3 = masalah[3]
    bk = best_known[3]
    # E2: ukuran populasi
    R["populasi"] = {p: ringkas_s1(jalan_s1(m3, N_ULANG, n_pop=p), bk) for p in (10, 20, 50, 100)}
    print("populasi", R["populasi"])
    # E3: jumlah generasi
    R["generasi"] = {g: ringkas_s1(jalan_s1(m3, N_ULANG, n_generasi=g), bk) for g in (50, 100, 200, 500)}
    print("generasi", R["generasi"])
    # E4: probabilitas mutasi
    pm_list = (0.001, 0.01, 0.05, 0.1, 0.3, 0.5)
    runs_pm = {pm: jalan_s1(m3, N_ULANG, pm=pm) for pm in pm_list}
    R["mutasi"] = {pm: ringkas_s1(r, bk) for pm, r in runs_pm.items()}
    print("mutasi", R["mutasi"])
    # E5: probabilitas crossover
    R["crossover_pc"] = {pc: ringkas_s1(jalan_s1(m3, N_ULANG, pc=pc), bk) for pc in (0.5, 0.7, 0.8, 0.9, 1.0)}
    # E6: variasi operator
    R["operator"] = {
        "Turnamen + uniform": ringkas_s1(jalan_s1(m3, N_ULANG), bk),
        "Turnamen + satu titik": ringkas_s1(jalan_s1(m3, N_ULANG, crossover="satu_titik"), bk),
        "Roulette + uniform": ringkas_s1(jalan_s1(m3, N_ULANG, seleksi="roulette"), bk),
    }
    print("operator", R["operator"])
    # E7: pengujian berulang 30 kali (skenario 2 dan 3)
    R["berulang"] = {}
    for k in (2, 3):
        runs = jalan_s1(masalah[k], N_ULANG_PANJANG)
        R["berulang"][k] = ringkas_s1(runs, best_known[k])
        R["berulang"][k]["nilai"] = [r["fitness"] for r in runs]

    # --- Grafik konvergensi skenario 2 dan 3
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for a, k in zip(ax, (2, 3)):
        r = S1.algoritma_genetika(masalah[k], seed=42)
        a.plot(r["riwayat_terbaik"], label="Fitness terbaik", color="#1f4e79", lw=2)
        a.plot(r["riwayat_rata2"], label="Fitness rata-rata populasi", color="#c55a11", lw=1.2)
        a.axhline(masalah[k].fitness_maks, ls="--", color="gray", lw=1, label="Batas atas (Σ prioritas)")
        a.set_title(f"Skenario {k}"); a.set_xlabel("Generasi"); a.set_ylabel("Fitness")
        a.grid(alpha=.3)
    ax[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig("gambar/s1_konvergensi.png"); plt.close(fig)

    # --- Konvergensi rata-rata untuk berbagai Pm
    fig, a = plt.subplots(figsize=(6.5, 3.6))
    for pm, runs in runs_pm.items():
        n = len(runs[0]["riwayat_terbaik"])
        rata = [st.mean(r["riwayat_terbaik"][g] for r in runs) for g in range(n)]
        a.plot(rata, label=f"Pm = {pm}")
    a.set_xlabel("Generasi"); a.set_ylabel("Rata-rata fitness terbaik (10 run)")
    a.set_title("Pengaruh probabilitas mutasi (Skenario 3)"); a.grid(alpha=.3); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig("gambar/s1_mutasi.png"); plt.close(fig)

    # --- Grafik ukuran populasi
    fig, a = plt.subplots(figsize=(5.5, 3.4))
    ps = list(R["populasi"])
    a.errorbar([str(p) for p in ps], [R["populasi"][p]["rata2"] for p in ps],
               yerr=[R["populasi"][p]["std"] for p in ps], marker="o", capsize=4, color="#1f4e79")
    a.set_xlabel("Ukuran populasi"); a.set_ylabel("Fitness akhir (rata-rata ± std)")
    a.set_title("Pengaruh ukuran populasi (Skenario 3, 200 generasi)"); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig("gambar/s1_populasi.png"); plt.close(fig)

    # --- Jadwal terbaik (visual) untuk skenario 2 dan 3 + simpan teksnya
    R["jadwal_terbaik"] = {}
    for k in (2, 3):
        m = masalah[k]
        r = S1.algoritma_genetika(m, n_pop=100, n_generasi=500, seed=7)
        ev = S1.evaluasi(r["kromosom"], m)
        R["jadwal_terbaik"][k] = {"fitness": r["fitness"], "terjadwal": ev["terjadwal"],
                                  "bentrok": ev["bentrok"], "lunak": ev["lunak"],
                                  "kromosom": r["kromosom"],
                                  "baris": [(S1.HARI[h], S1.jam(a_), S1.jam(b_), n, j, ok)
                                            for h, a_, b_, n, j, ok in S1.daftar_jadwal(r["kromosom"], m)]}
        gambar_jadwal(r["kromosom"], m, f"gambar/s1_jadwal_skenario{k}.png",
                      f"Jadwal mingguan terbaik hasil GA - Skenario {k} (fitness {r['fitness']:.0f})")
        manual = S1.jadwal_manual(m)
        gambar_jadwal(manual, m, f"gambar/s1_jadwal_manual_skenario{k}.png",
                      f"Jadwal manual sebelum optimasi - Skenario {k}")


WARNA = {"Kuliah": "#7f7f7f", "Mengerjakan tugas": "#c00000", "Belajar mandiri": "#1f4e79",
         "Organisasi": "#7030a0", "Olahraga": "#548235", "Kursus bahasa": "#bf8f00",
         "Kerja paruh waktu": "#c55a11"}


def gambar_jadwal(krom, m, nama_file, judul):
    fig, a = plt.subplots(figsize=(10, 5.6))
    for h, t0, t1, nama, jenis, ok in S1.daftar_jadwal(krom, m):
        warna = WARNA["Kuliah"] if jenis == "Kuliah" else WARNA.get(nama, "#444")
        a.add_patch(plt.Rectangle((h + 0.04, S1.JAM_AWAL + t0), 0.92, t1 - t0,
                                  facecolor=warna, alpha=0.85 if ok else 0.45,
                                  edgecolor="red" if not ok else "white",
                                  lw=2.2 if not ok else 1, hatch=None if ok else "//"))
        label = nama if len(nama) <= 18 else nama[:17] + "."
        a.text(h + 0.5, S1.JAM_AWAL + (t0 + t1) / 2, label, ha="center", va="center",
               fontsize=6.5, color="white", wrap=True)
    a.set_xlim(0, 7); a.set_ylim(S1.JAM_AKHIR, S1.JAM_AWAL)
    a.set_xticks([i + 0.5 for i in range(7)]); a.set_xticklabels(S1.HARI)
    a.set_yticks(range(S1.JAM_AWAL, S1.JAM_AKHIR + 1))
    a.set_yticklabels([f"{j:02d}.00" for j in range(S1.JAM_AWAL, S1.JAM_AKHIR + 1)], fontsize=7)
    a.grid(axis="y", alpha=.3)
    for i in range(1, 7):
        a.axvline(i, color="#ccc", lw=.8)
    a.set_title(judul)
    leg = [Patch(color=c, label=n) for n, c in WARNA.items()]
    leg.append(Patch(facecolor="white", edgecolor="red", hatch="//", label="Bentrok"))
    a.legend(handles=leg, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout(); fig.savefig(nama_file); plt.close(fig)


# ===========================================================================
# SOAL 2 - KNAPSACK BELANJA
# ===========================================================================
def jalan_s2(barang, anggaran, n, **kw):
    out = []
    for seed in range(n):
        t0 = time.perf_counter()
        r = S2.algoritma_genetika(barang, anggaran, seed=seed, **kw)
        r["waktu"] = time.perf_counter() - t0
        out.append(r)
    return out


def ringkas_s2(runs, optimum):
    f = [r["fitness"] for r in runs]
    d = ringkas(f)
    d["capai_optimum"] = sum(1 for x in f if x >= optimum)
    d["gap_rata2_persen"] = round(100 * (optimum - st.mean(f)) / optimum, 2)
    d["generasi_rata2"] = round(st.mean(r["generasi_ditemukan"] for r in runs), 1)
    d["waktu_rata2"] = round(st.mean(r["waktu"] for r in runs), 4)
    return d


def eksperimen_soal2():
    print("== SOAL 2 ==")
    R = HASIL["soal2"]
    data = {k: S2.buat_dataset(k) for k in (1, 2, 3)}
    opt = {}
    R["skenario"] = {}
    for k, (b, ang) in data.items():
        t0 = time.perf_counter(); x_dp = S2.optimal_dp(b, ang); t_dp = time.perf_counter() - t0
        h_dp, v_dp = S2.total_harga_nilai(x_dp, b)
        opt[k] = v_dp
        t_bf = None
        if len(b) <= 15:
            t0 = time.perf_counter(); S2.brute_force(b, ang); t_bf = time.perf_counter() - t0
        runs = jalan_s2(b, ang, N_ULANG)
        d = ringkas_s2(runs, v_dp)
        hm, vm = S2.total_harga_nilai(S2.manual_prioritas(b, ang), b)
        hg, vg = S2.total_harga_nilai(S2.greedy_rasio(b, ang), b)
        d.update({"n_barang": len(b), "anggaran": ang, "total_harga_semua": sum(x[1] for x in b),
                  "optimum": v_dp, "harga_optimum": h_dp, "waktu_dp": round(t_dp, 4),
                  "waktu_bf": None if t_bf is None else round(t_bf, 4),
                  "manual": vm, "harga_manual": hm, "greedy": vg, "harga_greedy": hg,
                  "ruang_solusi": f"{2 ** len(b):.2e}"})
        R["skenario"][k] = d
        print("skenario", k, d)
    R["optimum"] = opt

    b3, a3 = data[3]
    o3 = opt[3]
    R["populasi"] = {p: ringkas_s2(jalan_s2(b3, a3, N_ULANG, n_pop=p), o3) for p in (10, 20, 50, 100)}
    R["generasi"] = {g: ringkas_s2(jalan_s2(b3, a3, N_ULANG, n_generasi=g), o3) for g in (25, 50, 100, 200, 500)}
    pm_list = (0.001, 0.01, 0.02, 0.05, 0.1, 0.3)
    runs_pm = {pm: jalan_s2(b3, a3, N_ULANG, pm=pm) for pm in pm_list}
    R["mutasi"] = {pm: ringkas_s2(r, o3) for pm, r in runs_pm.items()}
    R["crossover_pc"] = {pc: ringkas_s2(jalan_s2(b3, a3, N_ULANG, pc=pc), o3) for pc in (0.5, 0.7, 0.8, 0.9, 1.0)}
    R["seleksi"] = {
        "Turnamen": ringkas_s2(jalan_s2(b3, a3, N_ULANG), o3),
        "Roulette wheel": ringkas_s2(jalan_s2(b3, a3, N_ULANG, seleksi="roulette"), o3),
    }
    R["berulang"] = {}
    for k in (2, 3):
        b, ang = data[k]
        runs = jalan_s2(b, ang, N_ULANG_PANJANG)
        R["berulang"][k] = ringkas_s2(runs, opt[k])
        R["berulang"][k]["nilai"] = [r["fitness"] for r in runs]
    # konfigurasi yang lebih kuat untuk skenario 3
    R["berulang_kuat"] = ringkas_s2(jalan_s2(b3, a3, N_ULANG_PANJANG, n_pop=100, n_generasi=300, pm=0.02), o3)
    print(R)

    # grafik konvergensi
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for a, k in zip(ax, (2, 3)):
        b, ang = data[k]
        r = S2.algoritma_genetika(b, ang, n_generasi=200 if k == 3 else 100, seed=42)
        a.plot(r["riwayat_terbaik"], label="Fitness terbaik", color="#1f4e79", lw=2)
        a.plot(r["riwayat_rata2"], label="Fitness rata-rata populasi", color="#c55a11", lw=1.2)
        a.axhline(opt[k], ls="--", color="gray", lw=1, label="Optimum (DP)")
        a.set_title(f"Skenario {k}"); a.set_xlabel("Generasi"); a.set_ylabel("Total manfaat")
        a.grid(alpha=.3)
    ax[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig("gambar/s2_konvergensi.png"); plt.close(fig)

    fig, a = plt.subplots(figsize=(6.5, 3.6))
    for pm, runs in runs_pm.items():
        n = len(runs[0]["riwayat_terbaik"])
        a.plot([st.mean(r["riwayat_terbaik"][g] for r in runs) for g in range(n)], label=f"Pm = {pm}")
    a.axhline(o3, ls="--", color="gray", lw=1, label="Optimum (DP)")
    a.set_xlabel("Generasi"); a.set_ylabel("Rata-rata manfaat terbaik (10 run)")
    a.set_title("Pengaruh probabilitas mutasi (Skenario 3)"); a.grid(alpha=.3); a.legend(fontsize=8)
    a.set_ylim(o3 * 0.85, o3 * 1.01)
    fig.tight_layout(); fig.savefig("gambar/s2_mutasi.png"); plt.close(fig)

    # perbandingan metode skenario 2
    fig, a = plt.subplots(figsize=(6, 3.4))
    sk = R["skenario"]
    lab, val = [], []
    for k in (1, 2, 3):
        lab.append(f"S{k}")
    metode = [("Manual", "manual"), ("Greedy rasio", "greedy"), ("GA (rata-rata)", "rata2"), ("Optimum DP", "optimum")]
    lebar = 0.2
    for j, (nm, key) in enumerate(metode):
        a.bar([i + j * lebar for i in range(3)], [100 * sk[k][key] / sk[k]["optimum"] for k in (1, 2, 3)],
              width=lebar, label=nm)
    a.set_xticks([i + 1.5 * lebar for i in range(3)]); a.set_xticklabels(["Skenario 1", "Skenario 2", "Skenario 3"])
    a.set_ylabel("% terhadap optimum"); a.set_ylim(60, 102); a.legend(fontsize=8, loc="lower right"); a.grid(axis="y", alpha=.3)
    a.set_title("Perbandingan kualitas solusi")
    fig.tight_layout(); fig.savefig("gambar/s2_perbandingan.png"); plt.close(fig)


if __name__ == "__main__":
    t0 = time.time()
    eksperimen_soal2()
    eksperimen_soal1()
    with open("hasil/eksperimen.json", "w") as f:
        json.dump(HASIL, f, indent=1, default=str)
    print(f"Selesai dalam {time.time() - t0:.0f} detik")
