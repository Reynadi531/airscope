"""Uji tambahan untuk laporan AirScope Jakarta.

Data, pembagian latih/uji, dan algoritma mengikuti AirScope_Jakarta_simple.ipynb.
Pakai: python validasi.py [data|kasus|klasifikasi|regresi|klaster] [--csv berkas.csv]
Tanpa nama bagian, semua bagian dijalankan berurutan.
"""
import argparse

import numpy as np
import pandas as pd

URL = "https://docs.google.com/spreadsheets/d/1eFU-AcVYuStAngvfTgGENs_Btl0UsSXK/export?format=csv"
FITUR = ["pm_sepuluh", "pm_duakomalima", "sulfur_dioksida", "karbon_monoksida", "ozon", "nitrogen_dioksida"]
FITUR_A = [f for f in FITUR if f != "pm_duakomalima"]
FITUR_B = FITUR_A + ["pm25_kemarin"]
KELAS = ["BAIK", "SEDANG", "TIDAK SEHAT"]
K_KNN, K_KLASTER = 5, 4


def cek_kategori(x):
    if x <= 50: return "BAIK"
    if x <= 100: return "SEDANG"
    if x <= 200: return "TIDAK SEHAT"
    return "SANGAT TIDAK SEHAT"


def muat(sumber):
    mentah = pd.read_csv(sumber, na_values=["N/A", "-", "---", "", "TIDAK ADA DATA"])
    df = mentah.copy()
    df["stasiun"] = df["stasiun"].str.extract(r"(DKI\d)")[0]
    berlabel = df.dropna(subset=["kategori"])
    lengkap = berlabel.dropna()
    bersih = lengkap[lengkap["max"].apply(cek_kategori) == lengkap["kategori"]].copy()
    bersih["kategori"] = bersih["kategori"].replace("SANGAT TIDAK SEHAT", "TIDAK SEHAT")
    # tanggal dibuat setelah pembersihan: data mentah memuat tanggal mustahil (2025-09-31) pada baris tanpa label
    bersih["tgl"] = pd.to_datetime(dict(year=bersih["periode_data"] // 100, month=bersih["bulan"], day=bersih["tanggal"]))
    bersih = bersih.sort_values(["stasiun", "tgl"]).reset_index(drop=True)
    return mentah, df, berlabel, lengkap, bersih


def bagi(y, seed):
    rng = np.random.default_rng(seed)
    uji = []
    for c in KELAS:
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        uji.extend(idx[:round(0.2 * len(idx))])
    latih = np.setdiff1d(np.arange(len(y)), uji)
    return latih, np.array(uji)


def skala(latih, *lain):
    m, s = latih.mean(0), latih.std(0)
    return [(a - m) / s for a in (latih, *lain)]


def nb_skor(Xl, yl, X, kelas=KELAS):
    skor = []
    for c in kelas:
        Xc = Xl[yl == c]
        m, v = Xc.mean(0), Xc.var(0)
        pdf = 1 / np.sqrt(2 * np.pi * v) * np.exp(-(X - m) ** 2 / (2 * v))
        skor.append(np.log(len(Xc) / len(Xl)) + np.log(pdf + 1e-300).sum(1))
    return np.array(skor).T


def nb(Xl, yl, X):
    return np.array(KELAS)[nb_skor(Xl, yl, X).argmax(1)]


def knn(Xl, yl, X, k):
    hasil = []
    for x in X:
        d = np.sqrt(((Xl - x) ** 2).sum(1))
        t = list(yl[np.argsort(d)[:k]])
        # max() mengambil kelas pertama jika seri, yaitu kelas tetangga terdekat
        hasil.append(max(dict.fromkeys(t), key=t.count))
    return np.array(hasil)


def metrik(y, p):
    baris = []
    for c in KELAS:
        tp = ((y == c) & (p == c)).sum()
        pr = tp / max((p == c).sum(), 1)
        rc = tp / (y == c).sum()
        baris.append([pr, rc, 2 * pr * rc / (pr + rc) if tp else 0])
    b = np.array(baris)
    return np.r_[(y == p).mean(), b.mean(0)], b


def ols(X, y):
    A = np.c_[np.ones(len(X)), X]
    return np.linalg.inv(A.T @ A) @ A.T @ y


def pred(X, b):
    return b[0] + X @ b[1:]


def metrik_reg(y, p):
    g = y - p
    return np.array([np.abs(g).mean(), np.sqrt((g ** 2).mean()),
                     1 - (g ** 2).sum() / ((y - y.mean()) ** 2).sum(), np.abs(g / y).mean() * 100])


def kmeans(X, k, rng, C=None, max_iter=300):
    C = X[rng.choice(len(X), k, replace=False)] if C is None else C
    for _ in range(max_iter):
        D = np.array([((X - c) ** 2).sum(1) for c in C])
        L = D.argmin(0)
        B = np.array([X[L == j].mean(0) if (L == j).any() else C[j] for j in range(k)])
        if np.allclose(B, C):
            break
        C = B
    return L, B, D.min(0).sum()


def kmeans_terbaik(X, k, seed, ulang=10):
    rng = np.random.RandomState(seed)
    return min((kmeans(X, k, rng) for _ in range(ulang)), key=lambda h: h[2])


def fmt(v, n=4):
    return " ".join(f"{x:.{n}f}" for x in np.atleast_1d(v))


def bagian_data(sumber):
    mentah, df, berlabel, lengkap, bersih = muat(sumber)
    print("mentah", len(mentah), "| berlabel", len(berlabel), "| lengkap", len(lengkap), "| bersih", len(bersih))
    print("nilai kosong pada baris berlabel:\n", berlabel.isna().sum()[lambda s: s > 0].to_string())
    print("baris yang hanya kosong di parameter_pencemar_kritis:",
          (berlabel["parameter_pencemar_kritis"].isna() & berlabel[FITUR + ["max"]].notna().all(axis=1)).sum())
    buang = berlabel.drop(lengkap.index)
    print("kategori baris tak lengkap yang dibuang:\n", buang["kategori"].value_counts().to_string())
    print("stasiun baris tak lengkap yang dibuang:\n", buang["stasiun"].value_counts().sort_index().to_string())
    print("label tidak konsisten:", len(lengkap) - len(bersih),
          "| SANGAT TIDAK SEHAT tersisa sebelum digabung:",
          (lengkap.loc[lengkap["max"].apply(cek_kategori) == lengkap["kategori"], "kategori"] == "SANGAT TIDAK SEHAT").sum())
    print("duplikat mentah:", mentah.duplicated().sum(), "| duplikat stasiun-tanggal:", df.duplicated(["stasiun", "periode_data", "tanggal"]).sum())
    print("kelas:\n", bersih["kategori"].value_counts().to_string())
    print("persen:\n", (bersih["kategori"].value_counts(normalize=True) * 100).round(1).to_string())
    print("baris per stasiun:\n", bersih["stasiun"].value_counts().sort_index().to_string())
    print("maksimum:\n", bersih[FITUR].max().to_string())
    print("rentang tanggal:", bersih["tgl"].min().date(), bersih["tgl"].max().date())
    print("korelasi PM10-PM2.5:", round(bersih["pm_sepuluh"].corr(bersih["pm_duakomalima"]), 4))
    print("parameter kritis:\n", bersih["parameter_pencemar_kritis"].value_counts().to_string())


def bagian_kasus(sumber):
    from sklearn.cluster import KMeans
    from sklearn.linear_model import LinearRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    X = np.array([[30, 26], [39, 49], [41, 47], [64, 89], [53, 93], [52, 57]], float)
    y = np.array(["BAIK"] * 3 + ["SEDANG"] * 3)
    q = np.array([[40, 55.0]])
    bersih = muat(sumber)[-1]
    for a, k in zip(X, y):
        ada = ((bersih["pm_sepuluh"] == a[0]) & (bersih["pm_duakomalima"] == a[1]) & (bersih["kategori"] == k)).sum()
        print("sampel", a, k, "ada di data bersih:", ada, "baris")
    print("KNN:", knn(X, y, q, 3)[0], "|", KNeighborsClassifier(3).fit(X, y).predict(q)[0])
    s = nb_skor(X, y, q, ["BAIK", "SEDANG"])[0]
    s = np.exp(s - s.max())
    print("NB P(BAIK|q):", f"{s[0] / s.sum():.6f}", "|", f"{GaussianNB().fit(X, y).predict_proba(q)[0, 0]:.6f}")
    b = ols(X[:, :1], X[:, 1])
    m = LinearRegression().fit(X[:, :1], X[:, 1])
    print("Regresi:", fmt(b), "| pred", fmt(pred(np.array([[40.0]]), b)), "|", fmt(np.r_[m.intercept_, m.coef_]),
          fmt(m.predict([[40.0]])))
    C0 = X[[0, 3]]
    print("K-Means 1 iterasi:", kmeans(X, 2, None, C0, max_iter=1)[1].round(2).tolist(), "|",
          KMeans(2, init=C0, n_init=1, max_iter=1).fit(X).cluster_centers_.round(2).tolist())


def bagian_klasifikasi(sumber):
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    df = muat(sumber)[-1]
    X, y = df[FITUR].to_numpy(float), df["kategori"].to_numpy()
    l, u = bagi(y, 42)
    Xl, Xu = skala(X[l], X[u])
    p_nb, p_knn = nb(X[l], y[l], X[u]), knn(Xl, y[l], Xu, K_KNN)
    aturan = np.array([cek_kategori(v) for v in X[u].max(1)], object)
    print("latih", len(l), "uji", len(u), dict(zip(*np.unique(y[u], return_counts=True))))
    print("model: akurasi precision recall F1 (makro)")
    for nama, p in [("Selalu SEDANG", np.full(len(u), "SEDANG", object)), ("Aturan max", aturan), ("NB", p_nb), ("KNN", p_knn)]:
        m, b = metrik(y[u], p)
        print(f"{nama:14s}", fmt(m))
        if nama in ("NB", "KNN"):
            for c, r in zip(KELAS, b):
                print("   ", c, fmt(r))
    print("NB sama dengan sklearn:", (p_nb == GaussianNB().fit(X[l], y[l]).predict(X[u])).sum(), "/", len(u))
    print("KNN sama dengan sklearn:", (p_knn == KNeighborsClassifier(K_KNN).fit(Xl, y[l]).predict(Xu)).sum(), "/", len(u))
    sama = {tuple(r) for r in X[l]}
    print("baris uji yang nilainya sama persis dengan data latih:", sum(tuple(r) in sama for r in X[u]))

    salah = p_knn != y[u]
    mx = X[u].max(1)
    dekat = np.minimum(np.abs(mx - 50), np.abs(mx - 100)) <= 5
    print("KNN salah:", salah.sum(), "| dalam 5 poin dari batas 50/100:", (salah & dekat).sum(),
          "| data uji benar yang juga dekat batas:", (~salah & dekat).sum())
    for i in np.flatnonzero(salah)[:40]:
        print("   ", X[u][i].astype(int).tolist(), "max", int(mx[i]), y[u][i], "->", p_knn[i])

    # CV pada data latih, pembagian fold sama dengan notebook
    np.random.seed(42)
    lipat = np.array_split(np.random.permutation(len(Xl)), 5)
    yl = y[l]
    print("CV k: akurasi F1-macro")
    for k in range(1, 16, 2):
        s = []
        for i in range(5):
            t = np.concatenate([lipat[j] for j in range(5) if j != i])
            s.append(metrik(yl[lipat[i]], knn(Xl[t], yl[t], Xl[lipat[i]], k))[0][[0, 3]])
        print("   ", k, fmt(np.mean(s, 0)))

    r_nb, r_knn = [], []
    for seed in range(10):
        l, u = bagi(y, seed)
        Xl, Xu = skala(X[l], X[u])
        r_nb.append(metrik(y[u], nb(X[l], y[l], X[u]))[0])
        r_knn.append(metrik(y[u], knn(Xl, y[l], Xu, K_KNN))[0])
    for nama, r in [("NB", np.array(r_nb)), ("KNN", np.array(r_knn))]:
        print(f"{nama} 10 seed rata-rata", fmt(r.mean(0)), "| std", fmt(r.std(0)))
    print("KNN > NB pada F1:", (np.array(r_knn)[:, 3] > np.array(r_nb)[:, 3]).sum(), "dari 10 seed")


def bagian_regresi(sumber):
    from sklearn.linear_model import LinearRegression
    df = muat(sumber)[-1]
    df["pm25_kemarin"] = df.groupby("stasiun")["pm_duakomalima"].shift(1)
    df = df[df.groupby("stasiun")["tgl"].diff().dt.days == 1].reset_index(drop=True)
    y, kemarin = df["pm_duakomalima"].to_numpy(), df["pm25_kemarin"].to_numpy()
    A, B = df[FITUR_A].to_numpy(), df[FITUR_B].to_numpy()

    def semua(l, u):
        return {"Rata-rata": metrik_reg(y[u], np.full(len(u), y[l].mean())),
                "Persistensi": metrik_reg(y[u], kemarin[u]),
                "Model A": metrik_reg(y[u], pred(A[u], ols(A[l], y[l]))),
                "Model B": metrik_reg(y[u], pred(B[u], ols(B[l], y[l])))}

    def acak(seed):
        i = np.random.default_rng(seed).permutation(len(y))
        n = round(0.2 * len(y))
        return i[n:], i[:n]

    print("baris regresi:", len(y), "| MAE RMSE R2 MAPE")
    l, u = acak(42)
    for k, v in semua(l, u).items():
        print(f"{k:12s}", fmt(v))
    print("koefisien terstandar Model B:", dict(zip(FITUR_B, (ols(B[l], y[l])[1:] * B[l].std(0)).round(2).tolist())))
    print("koefisien terstandar Model A:", dict(zip(FITUR_A, (ols(A[l], y[l])[1:] * A[l].std(0)).round(2).tolist())))
    m = LinearRegression().fit(B[l], y[l])
    print("selisih prediksi maksimum vs sklearn:", np.abs(m.predict(B[u]) - pred(B[u], ols(B[l], y[l]))).max())
    r = [semua(*acak(s)) for s in range(10)]
    for k in r[0]:
        a = np.array([x[k] for x in r])
        print(f"{k} 10 seed rata-rata", fmt(a.mean(0)), "| std", fmt(a.std(0)))
    urut = np.argsort(df["tgl"].to_numpy(), kind="stable")
    batas = df["tgl"].iloc[urut[int(0.8 * len(y))]]
    l, u = np.flatnonzero(df["tgl"] < batas), np.flatnonzero(df["tgl"] >= batas)
    print("pembagian waktu, uji mulai", batas.date(), "latih", len(l), "uji", len(u))
    for k, v in semua(l, u).items():
        print(f"{k:12s}", fmt(v))


def bagian_klaster(sumber):
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    df = muat(sumber)[-1]
    X = skala(df[FITUR].to_numpy(float))[0]
    L, C, sse = kmeans_terbaik(X, K_KLASTER, 42)
    print("SSE", round(sse, 1), "silhouette", round(silhouette_score(X, L), 4))
    df["klaster"] = L
    print(df.groupby("klaster")[FITUR].mean().round(1).assign(n=df["klaster"].value_counts()).to_string())
    print((pd.crosstab(df["klaster"], df["kategori"], normalize="index") * 100).round(1).to_string())
    print((pd.crosstab(df["stasiun"], df["klaster"], normalize="index") * 100).round(1).to_string())
    sil, ari = [], []
    for s in range(10):
        Ls = kmeans_terbaik(X, K_KLASTER, s)[0]
        sil.append(silhouette_score(X, Ls))
        ari.append(adjusted_rand_score(L, Ls))
    print("10 seed: silhouette", fmt([min(sil), np.mean(sil), max(sil)]), "| ARI min/rata-rata/maks",
          fmt([min(ari), np.mean(ari), max(ari)]))


BAGIAN = {"data": bagian_data, "kasus": bagian_kasus, "klasifikasi": bagian_klasifikasi,
          "regresi": bagian_regresi, "klaster": bagian_klaster}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bagian", nargs="*", metavar="bagian", help=", ".join(BAGIAN))
    ap.add_argument("--csv", default=URL)
    a = ap.parse_args()
    if salah := set(a.bagian) - set(BAGIAN):
        ap.error(f"bagian tidak dikenal: {sorted(salah)}")
    for b in a.bagian or BAGIAN:
        print(f"\n=== {b} ===")
        BAGIAN[b](a.csv)
