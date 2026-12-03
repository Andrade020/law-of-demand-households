"""
POF 2017-2018 (IBGE) -> base por Unidade de Consumo (UC) de despesas de CONSUMO
anualizadas e deflacionadas (R$ de 15/01/2018), por categoria em varios niveis.

Segue a "Memoria de Calculo" oficial do IBGE (R/Tabela de Despesa Geral.R,
Memoria_de_Calculo_20230929.zip):
  valor_anual = V8000_DEFLA * FATOR_ANUALIZACAO            (caso geral)
  valor_anual = V8000_DEFLA * FATOR_ANUALIZACAO * V9011    (quadros mensais:
                DESPESA_COLETIVA quadros 10,19; DESPESA_INDIVIDUAL 44,47,48,49,50;
                ALUGUEL_ESTIMADO sempre)
  codigo      = trunc(V9001/100)  -> casado com Tradutor_Despesa_Geral.xls
  consumo     = linhas do tradutor com Nivel_2 == 11 ("Despesas de Consumo")
                e Variavel == 'V8000_DEFLA'.
O IBGE nao filtra por forma de aquisicao (V9002): a despesa publicada inclui
aquisicoes nao monetarias (doacao, producao propria, troca, retirada do negocio)
e o aluguel estimado. Aqui guardamos tambem o total so monetario (V9002 1-6).

Uso:  python 01_build_pof_uc.py   (le ../txt/*.txt e ../tradutores/*.xls; grava ../out/)
"""
import os, re, sys, unicodedata, time
import numpy as np
import pandas as pd

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TXT = os.path.join(BASE, "txt")
OUT = os.path.join(BASE, "out")
TRAD = os.path.join(BASE, "tradutores")
os.makedirs(OUT, exist_ok=True)

ID = ["UF", "ESTRATO_POF", "TIPO_SITUACAO_REG", "COD_UPA", "NUM_DOM", "NUM_UC"]

# ----------------------------------------------------------------- layouts
# (widths, names) copiados do programa oficial "Leitura dos Microdados - R.R"
LAYOUT = {
    "ALUGUEL_ESTIMADO": (
        [2, 4, 1, 9, 2, 1, 2, 7, 2, 10, 2, 2, 12, 10, 1, 2, 14, 14, 10],
        ["UF", "ESTRATO_POF", "TIPO_SITUACAO_REG", "COD_UPA", "NUM_DOM", "NUM_UC", "QUADRO",
         "V9001", "V9002", "V8000", "V9010", "V9011", "DEFLATOR", "V8000_DEFLA", "COD_IMPUT_VALOR",
         "FATOR_ANUALIZACAO", "PESO", "PESO_FINAL", "RENDA_TOTAL"]),
    "DESPESA_COLETIVA": (
        [2, 4, 1, 9, 2, 1, 2, 2, 7, 2, 4, 10, 2, 2, 1, 10, 1, 12, 10, 10, 1, 1, 2, 14, 14, 10, 5],
        ["UF", "ESTRATO_POF", "TIPO_SITUACAO_REG", "COD_UPA", "NUM_DOM", "NUM_UC", "QUADRO",
         "SEQ", "V9001", "V9002", "V9005", "V8000", "V9010", "V9011", "V9012", "V1904",
         "V1905", "DEFLATOR", "V8000_DEFLA", "V1904_DEFLA", "COD_IMPUT_VALOR",
         "COD_IMPUT_QUANTIDADE", "FATOR_ANUALIZACAO", "PESO", "PESO_FINAL", "RENDA_TOTAL", "V9004"]),
    "CADERNETA_COLETIVA": (
        [2, 4, 1, 9, 2, 1, 2, 3, 7, 2, 10, 12, 10, 1, 2, 14, 14, 10, 9, 4, 5, 9, 5],
        ["UF", "ESTRATO_POF", "TIPO_SITUACAO_REG", "COD_UPA", "NUM_DOM", "NUM_UC", "QUADRO",
         "SEQ", "V9001", "V9002", "V8000", "DEFLATOR", "V8000_DEFLA", "COD_IMPUT_VALOR",
         "FATOR_ANUALIZACAO", "PESO", "PESO_FINAL", "RENDA_TOTAL",
         "V9005", "V9007", "V9009", "QTD_FINAL", "V9004"]),
    "DESPESA_INDIVIDUAL": (
        [2, 4, 1, 9, 2, 1, 2, 2, 2, 7, 2, 10, 2, 2, 1, 1, 1, 12, 10, 1, 2, 14, 14, 10, 5],
        ["UF", "ESTRATO_POF", "TIPO_SITUACAO_REG", "COD_UPA", "NUM_DOM", "NUM_UC",
         "COD_INFORMANTE", "QUADRO", "SEQ", "V9001", "V9002", "V8000", "V9010", "V9011", "V9012",
         "V4104", "V4105", "DEFLATOR", "V8000_DEFLA", "COD_IMPUT_VALOR", "FATOR_ANUALIZACAO",
         "PESO", "PESO_FINAL", "RENDA_TOTAL", "V9004"]),
    "MORADOR": (
        [2, 4, 1, 9, 2, 1, 2, 2, 1, 2, 2, 4, 3, 1, 1, 1, 1, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1,
         1, 1, 1, 1, 1, 2, 1, 1, 2, 1, 1, 2, 1, 1, 1, 2, 1, 2, 14, 14, 10, 1, 20, 20, 20, 20],
        ["UF", "ESTRATO_POF", "TIPO_SITUACAO_REG", "COD_UPA", "NUM_DOM", "NUM_UC", "COD_INFORMANTE",
         "V0306", "V0401", "V04021", "V04022", "V04023", "V0403", "V0404", "V0405", "V0406", "V0407",
         "V0408", "V0409", "V0410", "V0411", "V0412", "V0413", "V0414", "V0415", "V0416",
         "V041711", "V041712", "V041721", "V041722", "V041731", "V041732", "V041741", "V041742",
         "V0418", "V0419", "V0420", "V0421", "V0422", "V0423", "V0424", "V0425", "V0426", "V0427",
         "V0428", "V0429", "V0430", "ANOS_ESTUDO", "PESO", "PESO_FINAL", "RENDA_TOTAL",
         "NIVEL_INSTRUCAO", "RENDA_DISP_PC", "RENDA_MONET_PC", "RENDA_NAO_MONET_PC", "DEDUCAO_PC"]),
}
for k, (w, n) in LAYOUT.items():
    assert len(w) == len(n), k

# quadros cujos valores sao mensais (multiplicar por V9011 = no. de meses)
MONTHLY_QUADROS = {"DESPESA_COLETIVA": {10, 19},
                   "DESPESA_INDIVIDUAL": {44, 47, 48, 49, 50},
                   "CADERNETA_COLETIVA": set()}


def read_fixed(name, usecols, chunksize=400_000):
    widths, names = LAYOUT[name]
    pos = np.cumsum([0] + widths)
    specs = [(int(pos[i]), int(pos[i + 1])) for i in range(len(widths))]
    idx = [names.index(c) for c in usecols if c in names]
    it = pd.read_fwf(os.path.join(TXT, name + ".txt"), colspecs=[specs[i] for i in idx],
                     names=[names[i] for i in idx], header=None, dtype=str,
                     chunksize=chunksize, encoding="latin-1")
    for ch in it:
        for c in ch.columns:
            ch[c] = pd.to_numeric(ch[c], errors="coerce")
        yield ch


def uc_key(df):
    # COD_UPA ja contem a UF; ESTRATO/SITUACAO sao atributos da UPA, mas mantemos a
    # chave completa por fidelidade a pratica do IBGE.
    return (df["UF"].astype("int64") * 10**17 + df["ESTRATO_POF"].astype("int64") * 10**13
            + df["TIPO_SITUACAO_REG"].astype("int64") * 10**12
            + (df["COD_UPA"].astype("int64") % 10**7) * 10**5  # COD_UPA sem os 2 digitos de UF
            + df["NUM_DOM"].astype("int64") * 10 + df["NUM_UC"].astype("int64"))


def slug(s, n=40):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = re.sub(r"[^A-Za-z0-9]+", "_", s.strip().lower()).strip("_")
    return s[:n].rstrip("_")


def mode_str(x):
    x = x.dropna()
    return x.mode().iloc[0] if len(x) else None


# ----------------------------------------------------------------- tradutores
def build_mapping():
    t = pd.read_excel(os.path.join(TRAD, "Tradutor_Despesa_Geral.xls"))
    a = pd.read_excel(os.path.join(TRAD, "Tradutor_Alimentação.xls"))
    c = t[(t.Nivel_2 == 11) & (t.Variavel == "V8000_DEFLA")].copy()
    assert not c.Codigo.duplicated().any()
    c = c.merge(a[["Codigo", "Nivel_1", "Descricao_1", "Nivel_2", "Descricao_2", "Nivel_3", "Descricao_3"]]
                .rename(columns=lambda s: "A_" + s if s != "Codigo" else s), on="Codigo", how="left")
    food = c.Nivel_3 == 1101
    assert c.loc[food, "A_Nivel_1"].notna().all()

    def lab(level_col, desc_col):
        return c.groupby(level_col)[desc_col].agg(mode_str)

    # codigos (str) e descricoes para cada nivel ---------------------------------
    n3 = c.Nivel_3.astype(int).astype(str)
    d3 = c.Nivel_3.map(lab("Nivel_3", "Descricao_3"))

    n4 = c.Nivel_4.fillna(c.Nivel_3).astype(int).astype(str)
    d4 = c.Nivel_4.map(lab("Nivel_4", "Descricao_4")).fillna(d3)
    n4[food] = "1101" + c.loc[food, "A_Nivel_1"].astype(int).map("{:02d}".format)
    d4[food] = c.loc[food, "A_Nivel_1"].map(lab("A_Nivel_1", "A_Descricao_1"))

    n5 = c.Nivel_5.fillna(c.Nivel_4).fillna(c.Nivel_3).astype(int).astype(str)
    d5 = c.Nivel_5.map(lab("Nivel_5", "Descricao_5")).fillna(d4)
    n5[food] = "1101" + c.loc[food, "A_Nivel_2"].astype(int).map("{:03d}".format)
    d5[food] = c.loc[food, "A_Nivel_2"].map(lab("A_Nivel_2", "A_Descricao_2"))

    n6, d6 = n5.copy(), d5.copy()
    f3 = food & c.A_Nivel_3.notna()
    n6[f3] = "1101" + c.loc[f3, "A_Nivel_3"].astype(int).map("{:04d}".format)
    d6[f3] = c.loc[f3, "A_Nivel_2"].map(lab("A_Nivel_2", "A_Descricao_2")) + ": " + \
        c.loc[f3, "A_Nivel_3"].map(lab("A_Nivel_3", "A_Descricao_3"))

    m = pd.DataFrame({"codigo": c.Codigo.astype(int)})
    for k, (n, d) in {3: (n3, d3), 4: (n4, d4), 5: (n5, d5), 6: (n6, d6)}.items():
        m[f"cod_n{k}"] = n.values
        m[f"desc_n{k}"] = d.values
        m[f"col_n{k}"] = ("c" + n + "_" + d.map(slug)).values
    # a label must be unique per code within level
    for k in (3, 4, 5, 6):
        assert m.groupby(f"cod_n{k}")[f"col_n{k}"].nunique().max() == 1, k
    m["desc_item_n3"] = d3.values
    return m, t


# ----------------------------------------------------------------- leitura despesas
def read_expenses(cons_codes):
    use = ID + ["QUADRO", "V9001", "V9002", "V8000_DEFLA", "V9011", "FATOR_ANUALIZACAO"]
    parts, log = [], []
    for name in ["DESPESA_COLETIVA", "CADERNETA_COLETIVA", "DESPESA_INDIVIDUAL", "ALUGUEL_ESTIMADO"]:
        t0 = time.time()
        n_rows = n_cons = n_na = 0
        v_all = v_cons = 0.0
        for ch in read_fixed(name, use):
            n_rows += len(ch)
            ch["codigo"] = (ch.V9001 // 100).astype("int64")
            if "V9011" not in ch:
                ch["V9011"] = np.nan
            if name == "ALUGUEL_ESTIMADO":
                mult = ch.V9011
            else:
                mult = np.where(ch.QUADRO.isin(MONTHLY_QUADROS[name]), ch.V9011, 1.0)
            ch["valor_anual"] = ch.V8000_DEFLA * ch.FATOR_ANUALIZACAO * mult
            n_na += int(ch.valor_anual.isna().sum())
            v_all += ch.valor_anual.sum()
            ch = ch[ch.codigo.isin(cons_codes) & ch.valor_anual.notna()]
            n_cons += len(ch)
            v_cons += ch.valor_anual.sum()
            ch = ch.assign(uc=uc_key(ch),
                           monetario=(ch.V9002 <= 6).astype("int8") if name != "ALUGUEL_ESTIMADO"
                           else np.int8(0),
                           fonte=name)
            g = ch.groupby(["uc", "codigo", "monetario"], as_index=False).valor_anual.sum()
            g["fonte"] = name
            parts.append(g)
        log.append(dict(arquivo=name, linhas=n_rows, linhas_consumo=n_cons, valor_NA=n_na,
                        share_valor_consumo=v_cons / v_all if v_all else np.nan,
                        seg=round(time.time() - t0, 1)))
        print(log[-1], flush=True)
    df = pd.concat(parts, ignore_index=True)
    df["fonte"] = df.fonte.astype("category")
    return df, pd.DataFrame(log)


def read_ucs():
    use = ID + ["COD_INFORMANTE", "V0306", "V0403", "PESO_FINAL", "RENDA_TOTAL"]
    mor = pd.concat(read_fixed("MORADOR", use), ignore_index=True)
    mor["uc"] = uc_key(mor)
    print("V0306 counts:", mor.V0306.value_counts().sort_index().to_dict())
    assert mor.groupby("uc").RENDA_TOTAL.nunique().max() == 1
    assert mor.groupby("uc").PESO_FINAL.nunique().max() == 1
    g = mor.groupby("uc")
    uc = g[ID + ["PESO_FINAL", "RENDA_TOTAL"]].first()
    uc["n_pessoas"] = g.size()
    ref = mor[mor.V0306 == 1].set_index("uc")
    uc["idade_pr"] = ref.V0403.reindex(uc.index)
    uc = uc.rename(columns={"RENDA_TOTAL": "renda_total_mensal"})
    uc["renda_total_anual"] = uc.renda_total_mensal * 12
    uc.insert(0, "id_uc", [f"UC{a:02d}{b:04d}{c}{d:09d}{e:02d}{f}" for a, b, c, d, e, f in
                            uc[ID].astype(int).itertuples(index=False)])
    return uc


# ----------------------------------------------------------------- estatisticas
def wquantile(x, w, qs):
    o = np.argsort(x)
    x, w = np.asarray(x)[o], np.asarray(w)[o]
    cw = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(qs, cw, x)


def top_share(x, w, p):
    o = np.argsort(x)[::-1]
    x, w = np.asarray(x)[o], np.asarray(w)[o]
    cw = np.cumsum(w) / w.sum()
    k = np.searchsorted(cw, p)  # inclui a unidade que cruza o limiar
    return (x[:k + 1] * w[:k + 1]).sum() / (x * w).sum()


def hill(x, w, p, weighted=True):
    """Hill alpha usando as observacoes acima do quantil (1-p). Retorna (alpha, k, limiar)."""
    o = np.argsort(x)[::-1]
    x, w = np.asarray(x, float)[o], np.asarray(w, float)[o]
    if weighted:
        cw = np.cumsum(w) / w.sum()
        k = int(np.searchsorted(cw, p))
    else:
        k = int(round(p * len(x)))
    xk = x[k]
    lx = np.log(x[:k] / xk)
    ww = w[:k] if weighted else np.ones(k)
    return 1.0 / ((lx * ww).sum() / ww.sum()), k, xk


# ----------------------------------------------------------------- main
def main():
    m, trad = build_mapping()
    m.to_csv(os.path.join(OUT, "mapeamento_codigo_categorias.csv"), index=False, encoding="utf-8")
    cons_codes = set(m.codigo)

    exp, log = read_expenses(cons_codes)
    log.to_csv(os.path.join(OUT, "log_leitura.csv"), index=False)
    uc = read_ucs()
    print("UCs:", len(uc), "soma pesos:", uc.PESO_FINAL.sum())

    miss = ~exp.uc.isin(uc.index)
    print("linhas de despesa sem UC no MORADOR:", int(miss.sum()))
    exp = exp[~miss]

    # long, nivel item (codigo 5 digitos) ---------------------------------
    item = exp.groupby(["uc", "codigo", "monetario"], as_index=False).valor_anual.sum()
    item["id_uc"] = uc.id_uc.reindex(item.uc).values
    item[["id_uc", "codigo", "monetario", "valor_anual"]].to_parquet(
        os.path.join(OUT, "pof_uc_item_long.parquet"), index=False)

    # totais por UC ----------------------------------------------------------
    is_ae = item.codigo == 1  # 1 = aluguel estimado ("Aluguel nao monetario", unico codigo)
    tot = item.groupby("uc").valor_anual.sum()
    uc["consumo_total"] = tot.reindex(uc.index).fillna(0)
    uc["aluguel_estimado"] = item[is_ae].groupby("uc").valor_anual.sum().reindex(uc.index).fillna(0)
    uc["consumo_sem_aluguel_estimado"] = uc.consumo_total - uc.aluguel_estimado
    uc["consumo_monetario"] = item[item.monetario == 1].groupby("uc").valor_anual.sum() \
        .reindex(uc.index).fillna(0)
    uc["consumo_nao_monetario_sem_ae"] = uc.consumo_sem_aluguel_estimado - uc.consumo_monetario

    covars = ["id_uc"] + ID + ["PESO_FINAL", "n_pessoas", "idade_pr", "renda_total_mensal",
                              "renda_total_anual", "consumo_total", "aluguel_estimado",
                              "consumo_sem_aluguel_estimado", "consumo_monetario",
                              "consumo_nao_monetario_sem_ae"]

    stats = []
    labels = []
    for k in (3, 4, 5, 6):
        mm = m.set_index("codigo")[f"col_n{k}"]
        x = item.assign(cat=item.codigo.map(mm)).groupby(["uc", "cat"]).valor_anual.sum().unstack(fill_value=0.0)
        cols = sorted(m[f"col_n{k}"].unique(), key=lambda s: s.split("_")[0])
        x = x.reindex(index=uc.index, columns=cols, fill_value=0.0).fillna(0.0)
        assert np.allclose(x.sum(1), uc.consumo_total)
        wide = pd.concat([uc[covars], x.round(2)], axis=1)
        fn = os.path.join(OUT, f"pof_uc_categorias_nivel{k}.csv.gz")
        wide.to_csv(fn, index=False, compression="gzip", encoding="utf-8")
        zero = (x == 0)
        stats.append(dict(nivel=k, n_categorias=x.shape[1], n_categorias_presentes=int((~zero).any().sum()),
                          share_zeros_celulas=zero.values.mean(),
                          share_zeros_pond=(zero.mul(uc.PESO_FINAL, axis=0).sum() / uc.PESO_FINAL.sum()).mean(),
                          mediana_share_zeros_por_categoria=zero.mean().median()))
        lab = m.drop_duplicates(f"col_n{k}")[[f"col_n{k}", f"cod_n{k}", f"desc_n{k}"]]
        lab.columns = ["coluna", "codigo", "descricao"]
        lab = lab.set_index("coluna").reindex(cols)
        lab["nivel"] = k
        lab["share_ucs_zero"] = zero.mean().values
        lab["media_mensal_pond_R$"] = (x.mul(uc.PESO_FINAL, axis=0).sum() / uc.PESO_FINAL.sum() / 12).values
        labels.append(lab.reset_index())
        print(f"nivel {k}: {x.shape[1]} categorias -> {fn}", flush=True)
    pd.DataFrame(stats).to_csv(os.path.join(OUT, "stats_niveis.csv"), index=False)
    pd.concat(labels).to_csv(os.path.join(OUT, "categorias_labels.csv"), index=False, encoding="utf-8")

    # validacao + distribuicao ---------------------------------------------------
    w = uc.PESO_FINAL.values
    W = w.sum()
    val = {c + "_media_mensal": (uc[c] * w).sum() / W / 12 for c in
           ["consumo_total", "consumo_sem_aluguel_estimado", "aluguel_estimado", "consumo_monetario",
            "renda_total_anual"]}
    val["IBGE_publicado_despesa_consumo_mensal"] = 3764.51
    val["IBGE_publicado_rendimento_total_mensal"] = 5426.70
    val["n_ucs"] = len(uc)
    val["familias_expandidas"] = W
    val["n_ucs_consumo_zero"] = int((uc.consumo_total <= 0).sum())
    pd.Series(val).to_csv(os.path.join(OUT, "validacao.csv"), header=["valor"])
    print(pd.Series(val))

    rows = []
    for var in ["consumo_total", "consumo_sem_aluguel_estimado", "consumo_monetario"]:
        for unit in ["uc", "per_capita"]:
            xv = uc[var].values / (uc.n_pessoas.values if unit == "per_capita" else 1)
            pos = xv > 0
            r = dict(variavel=var, unidade=unit, n_pos=int(pos.sum()),
                     media_anual=(xv * w).sum() / W)
            for q, v in zip([.1, .25, .5, .75, .9, .99], wquantile(xv, w, [.1, .25, .5, .75, .9, .99])):
                r[f"p{int(q*100)}"] = v
            r["top1_share"] = top_share(xv, w, .01)
            r["top10_share"] = top_share(xv, w, .10)
            for p in (.01, .025, .05):
                a, kk, thr = hill(xv[pos], w[pos], p, weighted=True)
                r[f"hill_alpha_w_top{p*100:g}pct"] = a
                r[f"hill_k_top{p*100:g}pct"] = kk
                a2, _, _ = hill(xv[pos], w[pos], p, weighted=False)
                r[f"hill_alpha_unw_top{p*100:g}pct"] = a2
            rows.append(r)
    dist = pd.DataFrame(rows)
    dist.to_csv(os.path.join(OUT, "distribuicao_consumo.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
    print(dist.T)

    # Hill plot data (weighted), k = 0.25%..10%
    hp = []
    xv = uc.consumo_total.values
    for p in np.r_[0.0025:0.1001:0.0025]:
        a, kk, thr = hill(xv[xv > 0], w[xv > 0], p)
        hp.append(dict(top_share_pop=p, k=kk, limiar_anual=thr, alpha=a))
    pd.DataFrame(hp).to_csv(os.path.join(OUT, "hill_plot_consumo_total.csv"), index=False)


if __name__ == "__main__":
    main()
