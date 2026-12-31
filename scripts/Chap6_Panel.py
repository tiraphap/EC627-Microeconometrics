# MIT License
# Copyright (c) 2026 Tiraphap Fakthong
# See LICENSE file for full license text.

# %% [markdown]
# # บทที่ 6 แบบจำลองข้อมูลพาเนลเชิงเส้นและไม่เชิงเส้น (Chapter 6: Linear Panel Data and Nonlinear Panel Models)
#
# **EC627 เศรษฐมิติจุลภาค (Microeconometrics)** · รศ.ดร.ถิรภาพ ฟักทอง · คณะเศรษฐศาสตร์ มหาวิทยาลัยธรรมศาสตร์
#
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tiraphap/EC627-Microeconometrics/blob/master/scripts/Chap6_Panel.ipynb)

# %% [markdown]
# ## วัตถุประสงค์ของบท
#
# บทนี้ศึกษาการวิเคราะห์ข้อมูลพาเนล (panel data) ซึ่งเป็นข้อมูลที่สังเกตหน่วยเดียวกันซ้ำหลายช่วงเวลา ข้อมูลลักษณะนี้มีความสำคัญ เนื่องจากช่วยให้ผู้วิจัยควบคุมลักษณะเฉพาะของบุคคลที่ไม่ปรากฏในข้อมูลและไม่เปลี่ยนแปลงตามเวลาได้
#
# เมื่อจบบทนี้ ผู้เรียนควรสามารถแยกความผันแปรของตัวแปรออกเป็นความผันแปรระหว่างบุคคลและภายในบุคคล ประมาณค่าแบบจำลองเชิงเส้นด้วย pooled OLS, population-averaged, between, fixed effects, random effects และ first differences พร้อมทั้งเลือกใช้ standard error ที่เหมาะสมกับข้อมูลที่สังเกตซ้ำ นอกจากนี้ ผู้เรียนควรสามารถทดสอบและอภิปรายทางเลือกระหว่าง fixed effects กับ random effects ได้
#
# ในส่วนของแบบจำลองไม่เชิงเส้น ผู้เรียนควรสามารถประมาณค่าแบบจำลอง logit, Poisson และ negative binomial สำหรับข้อมูลพาเนล และอธิบายได้ว่าเหตุใดค่าสัมประสิทธิ์ของแต่ละวิธีจึงมีความหมายต่างกัน

# %% [markdown]
# ## ข้อมูลและแหล่งอ้างอิงหลัก
#
# บทนี้ใช้ข้อมูล 2 ชุด ชุดแรกใช้กับแบบจำลองเชิงเส้น ส่วนชุดที่ 2 ใช้กับแบบจำลองไม่เชิงเส้น
#
# **ชุดที่ 1** `Chap6_panel.xlsx` เป็นข้อมูลค่าจ้างจาก Panel Study of Income Dynamics (PSID) ของบุคคล 595 คน ตั้งแต่ปี 1976 ถึง 1982 รวม 4,165 ค่าสังเกต (Baltagi & Khanti-Akom, 1990, อ้างถึงใน Cameron & Trivedi, 2009) หน่วยสังเกตคือบุคคลในแต่ละปี และทุกคนมีข้อมูลครบ 7 ปี จึงเป็นพาเนลสมดุล (balanced panel)
#
# | ตัวแปร | ความหมาย | ลักษณะ |
# | --- | --- | --- |
# | `lwage` | ลอการิทึมของค่าจ้าง (ตัวแปรตาม) | ต่อเนื่อง |
# | `exp`, `exp2` | จำนวนปีของประสบการณ์ทำงานเต็มเวลา และค่ากำลังสอง | จำนวนเต็ม |
# | `wks` | จำนวนสัปดาห์ที่ทำงานในปีนั้น | จำนวนเต็ม |
# | `ed` | จำนวนปีการศึกษา ซึ่งคงที่ตามเวลาในข้อมูลชุดนี้ | จำนวนเต็ม |
# | `south` | มีค่าเป็น 1 หากอาศัยอยู่ในภาคใต้ของสหรัฐอเมริกา | ตัวแปรหุ่น |
# | `id`, `t` | รหัสบุคคล และลำดับปีตั้งแต่ 1 ถึง 7 | ตัวระบุ |
#
# **ชุดที่ 2** `Chap6_npanel.xlsx` เป็นข้อมูลจาก RAND Health Insurance Experiment ซึ่งสุ่มแผนประกันสุขภาพที่มีอัตราร่วมจ่ายต่างกันให้แก่ครอบครัว ข้อมูลที่ใช้มี 20,186 ค่าสังเกตจากบุคคล 5,908 คน แต่ละคนมีข้อมูลตั้งแต่ 1 ถึง 5 ปี จึงเป็นพาเนลไม่สมดุล (unbalanced panel) ข้อมูลชุดนี้ใกล้เคียงกับชุดที่ใช้ใน Deb and Trivedi (2002)
#
# | ตัวแปร | ความหมาย | ลักษณะ |
# | --- | --- | --- |
# | `dmdu` | มีค่าเป็น 1 หากพบแพทย์อย่างน้อย 1 ครั้งในปีนั้น | ตัวแปรหุ่น |
# | `mdu` | จำนวนครั้งที่พบแพทย์ในปีนั้น | จำนวนนับ |
# | `med` | ค่าใช้จ่ายทางการแพทย์ ไม่รวมบริการผู้ป่วยนอกด้านสุขภาพจิต | ต่อเนื่อง มีค่าเป็นศูนย์ได้ |
# | `lcoins` | ลอการิทึมของอัตราร่วมจ่ายบวก 1 โดยวัดอัตราร่วมจ่ายเป็นร้อยละ มีค่า 4 ค่า ได้แก่ 0, 3.2581, 3.9318 และ 4.5643 ซึ่งตรงกับอัตราร้อยละ 0, 25, 50 และ 95 ยกเว้นแผนที่มีค่าใช้จ่ายส่วนแรกรายบุคคล ซึ่งกำหนดค่าต่างออกไปตามที่แสดงในหัวข้อ 2.1 | ไม่ต่อเนื่อง |
# | `coins` | อัตราร่วมจ่ายของแผน (ร้อยละ) | ไม่ต่อเนื่อง |
# | `idp` | มีค่าเป็น 1 หากแผนกำหนดค่าใช้จ่ายส่วนแรกรายบุคคล (individual deductible) | ตัวแปรหุ่น |
# | `ndisease` | ดัชนีจำนวนโรคเรื้อรัง ซึ่งคงที่ตามเวลาในข้อมูลชุดนี้ | ต่อเนื่อง |
# | `female` | มีค่าเป็น 1 หากเป็นเพศหญิง | ตัวแปรหุ่น |
# | `age` | อายุในปีนั้น | ต่อเนื่อง |
# | `lfam` | ลอการิทึมของขนาดครอบครัว | ต่อเนื่อง |
# | `child` | มีค่าเป็น 1 หากอายุต่ำกว่า 18 ปี | ตัวแปรหุ่น |
# | `id`, `year` | รหัสบุคคล และปีของการทดลองตั้งแต่ 1 ถึง 5 | ตัวระบุ |
#
# ตัวแปร `dmdu` วัดการพบแพทย์ มิได้วัดการมีค่าใช้จ่ายทางการแพทย์ บุคคลที่ไม่ได้พบแพทย์ในปีหนึ่งยังอาจมีค่าใช้จ่ายประเภทอื่น เช่น ค่ายา ได้
#
# เนื้อหาของบทอิง Cameron and Trivedi (2009) บทที่ 8 และบทที่ 18 และ Angrist and Pischke (2009) บทที่ 5

# %% [markdown]
# ## ขอบเขตของ notebook
#
# notebook นี้ครอบคลุมการวิเคราะห์ข้อมูลพาเนลเชิงเส้นที่สอนในสไลด์บรรยาย ได้แก่ การสรุปความผันแปร สหสัมพันธ์ของค่าคลาดเคลื่อน pooled OLS, population-averaged, within, LSDV, between, random effects, first differences, การทดสอบ Hausman และการพยากรณ์
#
# ในส่วนของแบบจำลองไม่เชิงเส้น notebook ครอบคลุม logit, Poisson และ negative binomial แบบ pooled, population-averaged, random effects และ fixed effects รวมทั้ง Tobit แบบ random effects แบบจำลองที่ไม่มีคำสั่ง maximum likelihood เทียบเท่า Stata ใน statsmodels และ linearmodels คำนวณด้วยฟังก์ชันที่เขียนไว้ในบทนี้
#
# notebook ไม่ได้ประมาณค่าแบบจำลองที่มีผลเฉพาะของบุคคลและเวลา (two-way effects) และแบบจำลองสัมประสิทธิ์สุ่ม (random coefficients) ซึ่งสไลด์บรรยายกล่าวถึงในระดับแนวคิด ส่วนคำสั่ง `xtmelogit` ประมาณค่าแบบจำลองเดียวกับ `xtlogit, re`

# %% [markdown]
# ## วิธีใช้งานบน Google Colab
#
# ให้รันเซลล์ตามลำดับจากบนลงล่าง หรือเลือกเมนู Runtime แล้วเลือก Run all เซลล์แรกตรวจสอบแพ็กเกจ `openpyxl` ซึ่งใช้อ่านไฟล์ Excel และ `linearmodels` ซึ่งใช้ประมาณค่าแบบจำลองพาเนล หาก Colab ยังไม่มีแพ็กเกจใด เซลล์นี้จะติดตั้งให้โดยอัตโนมัติ ส่วนไฟล์ข้อมูลจะดาวน์โหลดจาก repository ของวิชาเมื่อเรียกใช้ครั้งแรก หากดาวน์โหลดไม่สำเร็จ ให้อัปโหลดไฟล์ `Chap6_panel.xlsx` และ `Chap6_npanel.xlsx` ผ่านแถบ Files ทางซ้ายมือ แล้วรันเซลล์นั้นอีกครั้ง

# %%
import importlib.util
import subprocess
import sys

# ติดตั้งแพ็กเกจที่ Google Colab ยังไม่มีให้ หากมีอยู่แล้วจะข้ามขั้นตอนนี้
for _pkg in ["openpyxl", "linearmodels"]:
    if importlib.util.find_spec(_pkg) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pkg])

# %%
import os
import urllib.parse
import urllib.request

DATA_URL = "https://raw.githubusercontent.com/tiraphap/EC627-Microeconometrics/master/data/"


def data_path(filename):
    """คืนที่อยู่ของไฟล์ข้อมูล: ใช้ไฟล์ในเครื่องก่อน หากไม่พบจึงดาวน์โหลดจาก repository ของวิชา"""
    for candidate in (filename, os.path.join("..", "data", filename), os.path.join("data", filename)):
        if os.path.exists(candidate) and os.path.getsize(candidate) > 0:
            return candidate
    partial = filename + ".part"
    try:
        urllib.request.urlretrieve(DATA_URL + urllib.parse.quote(filename), partial)
        os.replace(partial, filename)
    except Exception as err:
        if os.path.exists(partial):
            os.remove(partial)
        raise FileNotFoundError(
            f"Cannot find or download {filename}. Upload the file with the Files panel of Colab, then run this cell again."
        ) from err
    return filename

# %% [markdown]
# ### ฟังก์ชันประกอบ
#
# เซลล์ต่อไปนำเข้าไลบรารีและกำหนดฟังก์ชันสำหรับแสดงผล ฟังก์ชัน `coef_table` สร้างตารางค่าสัมประสิทธิ์พร้อม standard error ค่าสถิติทดสอบ p-value และช่วงเชื่อมั่นร้อยละ 95 โดยใช้การแจกแจง t เมื่อระบุองศาเสรี และใช้การแจกแจงปกติเมื่อไม่ระบุ ส่วนฟังก์ชัน `ols_cluster` ประมาณค่า OLS พร้อม cluster-robust standard error ตามสูตรปรับขนาดตัวอย่างเดียวกับ Stata กล่าวคือ คูณเมทริกซ์ความแปรปรวนด้วย
#
# $$ \frac{G}{G-1}\cdot\frac{N-1}{N-K} $$
#
# โดย $G$ คือจำนวนกลุ่ม $N$ คือจำนวนค่าสังเกต และ $K$ คือจำนวนพารามิเตอร์ ฟังก์ชัน `joint_test` ทดสอบสมมติฐานว่าค่าสัมประสิทธิ์ของตัวแปรอธิบายทุกตัวเท่ากับศูนย์พร้อมกัน ซึ่ง Stata รายงานที่ส่วนบนของตารางผล

# %%
import warnings
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels.panel import BetweenOLS, FirstDifferenceOLS, PanelOLS, PooledOLS, RandomEffects
from scipy import stats
from scipy.special import digamma, expit, gammaln, log_ndtr, logsumexp
from statsmodels.discrete.conditional_models import ConditionalPoisson
from statsmodels.nonparametric.smoothers_lowess import lowess

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)


def coef_table(b, se, names, df=None):
    """ตารางค่าสัมประสิทธิ์: ใช้การแจกแจง t เมื่อระบุ df และใช้การแจกแจงปกติเมื่อไม่ระบุ"""
    b, se = np.asarray(b, float), np.asarray(se, float)
    dist = stats.norm if df is None else stats.t(df)
    crit = dist.ppf(0.975)
    stat = "z" if df is None else "t"
    out = pd.DataFrame({"Coef.": b, "Std.Err.": se, stat: b / se, f"P>|{stat}|": 2 * dist.sf(np.abs(b / se)),
                        "CI low": b - crit * se, "CI high": b + crit * se}, index=list(names))
    return out


def show(table, title, digits=7):
    print(f"\n{title}")
    formats = {c: (lambda v: f"{v:.2f}") if c in ("t", "z") else (lambda v: f"{v:.3f}") if c.startswith("P>")
               else (lambda v: f"{v:.{digits}f}") for c in table.columns}
    print(table.to_string(formatters=formats))


def ols_cluster(y, X, groups):
    """OLS พร้อม cluster-robust standard error ตามสูตรของ Stata"""
    return sm.OLS(np.asarray(y, float), X.astype(float)).fit(
        cov_type="cluster", cov_kwds={"groups": np.asarray(groups)}, use_t=True)


def joint_test(b, v, names, df=None):
    """ทดสอบร่วมว่าค่าสัมประสิทธิ์ทุกตัวใน names เท่ากับศูนย์: แบบ F เมื่อระบุ df และแบบ Wald chi2 เมื่อไม่ระบุ"""
    names = list(names)
    k, b_k = len(names), b[names].to_numpy()
    wald = b_k @ np.linalg.solve(v.loc[names, names].to_numpy(), b_k)
    if df is None:
        print(f"Wald chi2({k}) = {wald:.2f}, p-value = {stats.chi2.sf(wald, k):.4f}")
    else:
        print(f"F({k}, {df}) = {wald / k:.2f}, p-value = {stats.f.sf(wald / k, k, df):.4f}")

# %% [markdown]
# # ส่วนที่ 1 แบบจำลองข้อมูลพาเนลเชิงเส้น
#
# ## 1.1 โครงสร้างของข้อมูลพาเนล
#
# แบบจำลองผลเฉพาะบุคคล (individual-effects model) เป็นจุดตั้งต้นของการวิเคราะห์ข้อมูลพาเนล แบบจำลองนี้กำหนดให้ค่าคลาดเคลื่อนมี 2 ส่วน ได้แก่ ส่วนที่คงที่สำหรับแต่ละบุคคลและส่วนที่เปลี่ยนแปลงตามเวลา
#
# $$ y_{it} = \alpha_i + x_{it}'\beta + \varepsilon_{it}, \qquad i = 1,\dots,N, \quad t = 1,\dots,T $$
#
# โดย $\alpha_i$ คือผลเฉพาะบุคคลที่ผู้วิจัยสังเกตไม่ได้ เช่น ความสามารถ และ $\varepsilon_{it}$ คือค่าคลาดเคลื่อนเฉพาะช่วงเวลา (idiosyncratic error) ประเด็นหลักของบทนี้คือ $\alpha_i$ สัมพันธ์กับตัวแปรอธิบายหรือไม่ เนื่องจากคำตอบกำหนดว่าตัวประมาณค่าใดให้ผลที่คงเส้นคงวา (consistent)
#
# ข้อมูลที่ใช้เป็นพาเนลสั้น (short panel) ซึ่งมีจำนวนบุคคลมากและจำนวนช่วงเวลาน้อย การอนุมานทางสถิติจึงอาศัยเงื่อนไขที่ $N$ มีขนาดใหญ่ ขณะที่ $T$ คงที่
#
# | รายการ | Stata | Python |
# | --- | --- | --- |
# | ระบุบุคคลและเวลา | `xtset id t` | `df.set_index(["id", "t"])` |
# | รูปแบบการสังเกต | `xtdescribe` | `groupby("id").size()` |
# | สถิติพรรณนา | `summarize` | `describe()` |

# %%
wage = pd.read_excel(data_path("Chap6_panel.xlsx")).sort_values(["id", "t"]).reset_index(drop=True)
xvars = ["exp", "exp2", "wks", "ed"]
xvary = ["exp", "exp2", "wks"]

print("Observations:", len(wage), "| individuals:", wage["id"].nunique(),
      "| years per person:", wage.groupby("id").size().min(), "to", wage.groupby("id").size().max())
print("\nFirst rows")
print(wage[["id", "t", "exp", "wks", "occ"]].head(3).to_string(index=False))
print("\nSummary statistics")
print(wage[["lwage", "exp", "exp2", "wks", "ed", "south"]].agg(["count", "mean", "std", "min", "max"]).T.round(4).to_string())

# %% [markdown]
# ผลลัพธ์แสดงว่าพาเนลมีบุคคล 595 คน และทุกคนมีข้อมูลครบ 7 ปี ค่าเฉลี่ยของ `lwage` เท่ากับ 6.6763 ประสบการณ์ทำงานเฉลี่ยเท่ากับ 19.85 ปี และจำนวนปีการศึกษาเฉลี่ยเท่ากับ 12.85 ปี

# %% [markdown]
# ## 1.2 ความผันแปรภายในบุคคลและระหว่างบุคคล
#
# ความผันแปรของตัวแปรในข้อมูลพาเนลแบ่งได้เป็น 2 ส่วน ส่วนแรกคือความผันแปรระหว่างบุคคล (between variation) ซึ่งวัดจากค่าเฉลี่ยของแต่ละคน ส่วนที่ 2 คือความผันแปรภายในบุคคล (within variation) ซึ่งวัดจากการเปลี่ยนแปลงรอบค่าเฉลี่ยของคนเดียวกัน
#
# $$ s_B^2 = \frac{1}{N-1}\sum_i (\bar x_i - \bar x)^2, \qquad s_W^2 = \frac{1}{NT-1}\sum_i\sum_t (x_{it}-\bar x_i)^2 $$
#
# การแยกส่วนนี้เป็นการพรรณนาข้อมูลและไม่ต้องอาศัยข้อสมมติเกี่ยวกับแบบจำลอง ผลที่ได้แสดงให้เห็นว่าตัวประมาณค่าแต่ละแบบมีความผันแปรสำหรับใช้ประมาณค่ามากน้อยเพียงใด กล่าวคือ ตัวประมาณค่า within ใช้เฉพาะความผันแปรภายในบุคคล ตัวประมาณค่า between ใช้เฉพาะความผันแปรระหว่างบุคคล ส่วน pooled OLS และ random effects ใช้ทั้ง 2 ส่วน
#
# | Stata | Python |
# | --- | --- |
# | `xtsum id t lwage ed exp exp2 wks south tdum1` | ฟังก์ชัน `xtsum` ในเซลล์ต่อไป |
# | `xttab south` | ฟังก์ชัน `xttab` |
# | `xttrans south, freq` | `pd.crosstab` ของค่าปีก่อนกับค่าปีปัจจุบัน |
#
# ในตาราง `xtsum` ค่าต่ำสุดและสูงสุดของส่วน within คำนวณจาก $x_{it}-\bar x_i+\bar x$ ซึ่งบวกค่าเฉลี่ยรวมกลับเข้าไปเพื่อให้อยู่ในหน่วยเดิม

# %%
def xtsum(data, variables, entity="id"):
    rows = []
    for v in variables:
        x = data[v].astype(float)
        means = x.groupby(data[entity]).mean()
        within = x - x.groupby(data[entity]).transform("mean") + x.mean()
        for label, z in (("overall", x), ("between", means), ("within", within)):
            rows.append([v, label, x.mean() if label == "overall" else np.nan, z.std(), z.min(), z.max()])
    return pd.DataFrame(rows, columns=["variable", "part", "mean", "std", "min", "max"]).set_index(["variable", "part"])


def xttab(data, v, entity="id"):
    overall = data[v].value_counts().sort_index()
    ever = data.groupby(v)[entity].nunique()
    n_entities = data[entity].nunique()
    share = data.groupby([entity, v]).size() / data.groupby(entity).size()
    return pd.DataFrame({"overall freq": overall, "overall %": 100 * overall / len(data),
                         "between freq": ever, "between %": 100 * ever / n_entities,
                         "within %": 100 * share.groupby(level=v).mean()})


def xttrans(data, v, entity="id"):
    """ความน่าจะเป็นของการเปลี่ยนสถานะระหว่างค่าสังเกตที่ต่อเนื่องกันของบุคคลเดียวกัน"""
    previous = data.groupby(entity)[v].shift(1).rename("previous")
    keep = previous.notna()
    return 100 * pd.crosstab(previous[keep].astype(int), data.loc[keep, v].astype(int).rename("current"),
                             normalize="index", margins=True)


print(xtsum(wage, ["id", "t", "lwage", "ed", "exp", "exp2", "wks", "south", "tdum1"]).round(4).to_string(na_rep=""))
yearly = wage.groupby("t")["lwage"].mean()
print("\nMean of lwage by year")
print(yearly.round(3).to_string())
print(f"Average annual change: {(yearly.iloc[-1] - yearly.iloc[0]) / 6:.3f}")
print("\nTabulation of south")
print(xttab(wage, "south").round(2).to_string())
south_before = wage.groupby("id")["south"].shift(1).dropna().astype(int).rename("previous")
print("\nTransition frequencies of south")
print(pd.crosstab(south_before, wage.loc[south_before.index, "south"].rename("current"), margins=True).to_string())
print("\nTransition probabilities of south (percent)")
print(xttrans(wage, "south").round(2).to_string())

# %% [markdown]
# ตัวแปร `ed` มีส่วนเบี่ยงเบนมาตรฐานภายในบุคคลเท่ากับศูนย์ เนื่องจากจำนวนปีการศึกษาของแต่ละคนไม่เปลี่ยนแปลงในช่วง 7 ปี ตัวประมาณค่า within จึงไม่สามารถประมาณค่าสัมประสิทธิ์ของตัวแปรนี้ได้ ในทางกลับกัน `t` และ `tdum1` ไม่มีความผันแปรระหว่างบุคคล เพราะทุกคนมีช่วงเวลาเดียวกัน
#
# ส่วนเบี่ยงเบนมาตรฐานของ `lwage` ระหว่างบุคคลเท่ากับ 0.3942 และภายในบุคคลเท่ากับ 0.2404 ความแตกต่างของค่าจ้างระหว่างคนจึงมากกว่าการเปลี่ยนแปลงของคนเดียวกันตามเวลา ส่วน `wks` มีความผันแปรภายในบุคคล (3.9419) มากกว่าระหว่างบุคคล (3.2840)
#
# ประสบการณ์ทำงาน `exp` มีส่วนเบี่ยงเบนมาตรฐานภายในบุคคลเท่ากับ 2.0002 ซึ่งเท่ากับของ `t` พอดี เนื่องจากประสบการณ์ของทุกคนเพิ่มขึ้นปีละ 1 ปี ข้อเท็จจริงนี้มีผลต่อการตีความ เพราะความผันแปรภายในบุคคลของ `exp` แยกจากแนวโน้มเวลาที่ทุกคนเผชิญร่วมกันไม่ได้
#
# ตาราง `xttab` ของ `south` แสดงข้อมูล 3 ส่วน ส่วน overall ระบุว่าค่าสังเกตร้อยละ 29.03 อยู่ในภาคใต้ ส่วน between ระบุว่าบุคคลร้อยละ 30.59 เคยอาศัยอยู่ในภาคใต้อย่างน้อย 1 ปี และส่วน within ระบุว่าผู้ที่เคยอยู่ในภาคใต้อาศัยอยู่ที่นั่นโดยเฉลี่ยร้อยละ 94.90 ของช่วงที่สังเกต ผลรวมของส่วน between เกินร้อยละ 100 เพราะบุคคลที่ย้ายถิ่นนับอยู่ในทั้ง 2 กลุ่ม
#
# ตารางความน่าจะเป็นของการเปลี่ยนสถานะแสดงว่าบุคคลที่อาศัยอยู่ในภาคใต้ในปีหนึ่งยังคงอยู่ในภาคใต้ในปีถัดไปร้อยละ 99.23 ตัวแปรนี้จึงแทบไม่มีความผันแปรภายในบุคคล และตัวประมาณค่า within ของ `south` จะมีความแม่นยำต่ำ

# %% [markdown]
# ### การแสดงข้อมูลด้วยกราฟ
#
# กราฟชุดแรกแสดงการเปลี่ยนแปลงตามเวลาของลอการิทึมค่าจ้างและจำนวนสัปดาห์ทำงานของบุคคล 20 คนแรก (Stata: `xtline`) กราฟชุดที่ 2 แสดงความสัมพันธ์ระหว่างค่าจ้างกับประสบการณ์ โดยเปรียบเทียบข้อมูลทั้งหมดกับข้อมูลที่เหลือเฉพาะความผันแปรภายในบุคคล (Stata: `xtdata, fe`) เส้นกำลังสองประมาณด้วย OLS และเส้น lowess ใช้ bandwidth 0.4 สำหรับข้อมูลทั้งหมด และ 0.8 ซึ่งเป็นค่าเริ่มต้นของ Stata สำหรับความผันแปรภายในบุคคล

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for _, person in wage[wage["id"] <= 20].groupby("id"):
    axes[0].plot(person["t"], person["lwage"], color="steelblue", alpha=0.6, linewidth=1)
    axes[1].plot(person["t"], person["wks"], color="steelblue", alpha=0.6, linewidth=1)
axes[0].set(title="Log wage, first 20 individuals", xlabel="t", ylabel="log wage")
axes[1].set(title="Weeks worked, first 20 individuals", xlabel="t", ylabel="weeks worked")
plt.tight_layout()
plt.show()

within = wage[["lwage", "exp"]] - wage.groupby("id")[["lwage", "exp"]].transform("mean") + wage[["lwage", "exp"]].mean()
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, data, title, span in ((axes[0], wage, "Overall variation", 0.4), (axes[1], within, "Within variation", 0.8)):
    grid = np.linspace(data["exp"].min(), data["exp"].max(), 100)
    smooth = lowess(data["lwage"], data["exp"], frac=span)
    ax.scatter(data["exp"], data["lwage"], s=5, color="lightgray", label="Actual data")
    ax.plot(grid, np.polyval(np.polyfit(data["exp"], data["lwage"], 2), grid), color="darkorange", label="Quadratic fit")
    ax.plot(smooth[:, 0], smooth[:, 1], color="steelblue", label="Lowess")
    ax.set(title=f"{title}: log wage and experience", xlabel="Years of experience", ylabel="log wage")
    ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# กราฟชุดแรกชี้ว่าเส้นค่าจ้างของแต่ละคนเริ่มจากระดับที่ต่างกันมากและมีแนวโน้มเพิ่มขึ้นใกล้เคียงกัน ลักษณะนี้สอดคล้องกับแบบจำลองที่มีผลเฉพาะบุคคล ขณะที่จำนวนสัปดาห์ทำงานส่วนใหญ่อยู่ระหว่าง 45 ถึง 52 สัปดาห์และไม่มีแนวโน้มเพิ่มขึ้นตามเวลา แต่บางคนมีจำนวนสัปดาห์ลดลงมากในบางปี ซึ่งสอดคล้องกับผลในตาราง `xtsum` ที่ `wks` มีความผันแปรภายในบุคคลมากกว่าระหว่างบุคคล ส่วนกราฟชุดที่ 2 แสดงให้เห็นว่าความสัมพันธ์ในข้อมูลทั้งหมดมีลักษณะโค้งคว่ำ ขณะที่ความสัมพันธ์ภายในบุคคลมีลักษณะเพิ่มขึ้นเกือบเป็นเส้นตรงและชันกว่า ความต่างนี้จะปรากฏอีกครั้งในค่าสัมประสิทธิ์ของตัวประมาณค่าแต่ละแบบ

# %% [markdown]
# ## 1.3 Pooled OLS และ cluster-robust standard error
#
# pooled OLS นำค่าสังเกตทุกบุคคลและทุกปีมารวมกัน แล้วประมาณค่าสมการเดียว
#
# $$ y_{it} = \alpha + x_{it}'\beta + u_{it}, \qquad u_{it} = (\alpha_i - \alpha) + \varepsilon_{it} $$
#
# ข้อสมมติที่ทำให้ตัวประมาณค่ามีความคงเส้นคงวาคือ ตัวแปรอธิบายต้องไม่สัมพันธ์กับ $u_{it}$ ซึ่งรวมถึงผลเฉพาะบุคคล $\alpha_i$ ด้วย หากผู้ที่มีความสามารถสูงได้รับการศึกษามากกว่า ข้อสมมตินี้ไม่เป็นจริง และสัมประสิทธิ์ของ `ed` จะรวมผลของความสามารถไว้ด้วย (Angrist & Pischke, 2009)
#
# standard error ที่โปรแกรมคำนวณเมื่อไม่ระบุตัวเลือก (default standard error) ต้องอาศัยข้อสมมติเพิ่มเติมว่า $u_{it}$ มีความแปรปรวนคงที่และไม่สัมพันธ์กันระหว่างค่าสังเกต ข้อสมมตินี้ไม่เหมาะกับข้อมูลพาเนล เพราะ $\alpha_i$ ปรากฏในค่าคลาดเคลื่อนของทุกปีของบุคคลเดียวกัน จึงควรใช้ cluster-robust standard error ซึ่งยอมให้ค่าคลาดเคลื่อนของบุคคลเดียวกันสัมพันธ์กันได้อย่างไม่จำกัดรูปแบบ แต่ยังคงข้อสมมติว่าบุคคลต่างคนเป็นอิสระต่อกันและมีจำนวนบุคคลมาก
#
# | Stata | Python |
# | --- | --- |
# | `regress lwage exp exp2 wks ed, vce(cluster id)` | `PooledOLS(y, X).fit(cov_type="clustered", cluster_entity=True, group_debias=True)` |
# | `regress lwage exp exp2 wks ed` | `PooledOLS(y, X).fit()` |
#
# ตัวเลือก `group_debias=True` ทำให้ linearmodels ใช้ตัวปรับขนาดตัวอย่างเดียวกับ Stata ตารางผลใช้การแจกแจง t ที่มีองศาเสรีเท่ากับจำนวนกลุ่มลบ 1 คือ 594 คอลัมน์ `Coef.` คือการเปลี่ยนแปลงของค่าคาดหมายของ `lwage` เมื่อตัวแปรเพิ่มขึ้น 1 หน่วยและตัวแปรอื่นคงที่ และเมื่อคูณ 100 จะตีความโดยประมาณเป็นร้อยละของค่าจ้าง ยกเว้น `exp` ซึ่งต้องพิจารณาร่วมกับ `exp2` โดยผลส่วนเพิ่มเท่ากับ $\beta_{exp}+2\beta_{exp2}\,exp$ ค่า R-squared คือสัดส่วนความผันแปรของ `lwage` ที่แบบจำลองอธิบายได้ และค่า root MSE คือค่าประมาณส่วนเบี่ยงเบนมาตรฐานของค่าคลาดเคลื่อน

# %%
panel = wage.set_index(["id", "t"])
y = panel["lwage"]
X = sm.add_constant(panel[xvars])
G = wage["id"].nunique()
cluster = dict(cov_type="clustered", cluster_entity=True, group_debias=True)

pooled = PooledOLS(y, X).fit(**cluster)
pooled_iid = PooledOLS(y, X).fit()
show(coef_table(pooled.params, pooled.std_errors, X.columns, df=G - 1), "Pooled OLS, cluster-robust standard errors")
joint_test(pooled.params, pooled.cov, xvars, df=G - 1)
show(coef_table(pooled_iid.params, pooled_iid.std_errors, X.columns, df=len(y) - 5), "Pooled OLS, default standard errors")
joint_test(pooled_iid.params, pooled_iid.cov, xvars, df=len(y) - 5)
print(f"\nN = {len(y)}, R-squared = {pooled.rsquared:.4f}, root MSE = {np.sqrt(pooled_iid.s2):.5f}")
print("Ratio of cluster-robust to default standard errors:")
print((pooled.std_errors / pooled_iid.std_errors).round(2).to_string())

# %% [markdown]
# ค่าสัมประสิทธิ์ของ `ed` เท่ากับ 0.0760 หมายความว่า เมื่อเปรียบเทียบบุคคลที่มีประสบการณ์และจำนวนสัปดาห์ทำงานเท่ากัน จำนวนปีการศึกษาที่ต่างกัน 1 ปีสัมพันธ์กับค่าจ้างที่ต่างกันโดยเฉลี่ยประมาณร้อยละ 7.6 โดยผู้ที่มีการศึกษาสูงกว่ามีค่าจ้างสูงกว่า ส่วนค่าสัมประสิทธิ์ของ `wks` เท่ากับ 0.0058 หมายความว่า จำนวนสัปดาห์ทำงานที่ต่างกัน 1 สัปดาห์สัมพันธ์กับค่าจ้างที่ต่างกันประมาณร้อยละ 0.6
#
# ค่าสัมประสิทธิ์ของ `exp` เป็นบวกและของ `exp2` เป็นลบ สะท้อนว่าค่าจ้างที่พยากรณ์เพิ่มตามประสบการณ์ในอัตราที่ลดลงจนถึงประมาณ 31 ปี แล้วจึงลดลง ค่า R-squared เท่ากับ 0.2836 หมายความว่า แบบจำลองอธิบายความผันแปรของลอการิทึมค่าจ้างได้ประมาณร้อยละ 28
#
# ค่าสัมประสิทธิ์ของตาราง 2 ตารางเท่ากัน แต่ standard error ต่างกันมาก cluster-robust standard error ของ `exp` เท่ากับ 0.0054 ซึ่งเป็น 2.27 เท่าของ default standard error และของ `ed` เท่ากับ 0.0052 ซึ่งเป็น 2.34 เท่า เหตุผลคือ ค่าสังเกตปีที่ 2 ของบุคคลเดิมให้ข้อมูลใหม่น้อยกว่าค่าสังเกตของบุคคลใหม่ การใช้ default standard error จึงทำให้ประเมินความแม่นยำของค่าประมาณสูงเกินจริง
#
# cluster-robust standard error แก้เฉพาะการอนุมานทางสถิติ มิได้แก้ความเอนเอียงที่เกิดจากความสัมพันธ์ระหว่าง $\alpha_i$ กับตัวแปรอธิบาย ค่าสัมประสิทธิ์ 0.0760 จึงยังไม่ใช่ผลเชิงสาเหตุของการศึกษา

# %% [markdown]
# ## 1.4 สหสัมพันธ์ตามเวลาของค่าคลาดเคลื่อน
#
# สหสัมพันธ์ของ residual จาก pooled OLS บอกว่าค่าคลาดเคลื่อนของบุคคลเดียวกันสัมพันธ์กันมากเพียงใด ข้อมูลนี้ใช้ประกอบการเลือกโครงสร้างสหสัมพันธ์ของวิธี feasible generalized least squares (FGLS) ซึ่งเป็นวิธีกำลังสองน้อยที่สุดที่ใช้เมทริกซ์ความแปรปรวนที่ประมาณจากข้อมูล ในหัวข้อถัดไป
#
# แบบจำลอง random effects ซึ่งกำหนดให้ $\alpha_i$ เป็นอิสระต่อกันและมีการแจกแจงเดียวกัน (independent and identically distributed หรือ iid) ระหว่างบุคคล $\varepsilon_{it}$ เป็น iid ระหว่างบุคคลและช่วงเวลา และทั้ง 2 ส่วนเป็นอิสระจากกัน มีนัยว่าสหสัมพันธ์ของค่าคลาดเคลื่อนรวมเท่ากันทุกระยะห่างของเวลา ค่านี้เรียกว่า intraclass correlation
#
# $$ \mathrm{Cor}(u_{it}, u_{is}) = \rho_u = \frac{\sigma_\alpha^2}{\sigma_\alpha^2 + \sigma_\varepsilon^2}, \qquad t \neq s $$
#
# | Stata | Python |
# | --- | --- |
# | `correlate lwage L.lwage` | `corr` กับ `groupby("id").shift(1)` |
# | ``corr uhat L`j'.uhat`` | ฟังก์ชัน `lag_corr` |

# %%
def lag_corr(series, entity, lag):
    """สหสัมพันธ์ระหว่างค่าปัจจุบันกับค่าย้อนหลัง lag ช่วงของบุคคลเดียวกัน"""
    return series.corr(series.groupby(entity).shift(lag))


uhat = pd.Series(np.asarray(y) - X.to_numpy() @ pooled.params.to_numpy(), index=wage.index)
resid_ac = [lag_corr(uhat, wage["id"], j) for j in range(1, 7)]

print(f"Correlation of lwage and its first lag: {lag_corr(wage['lwage'], wage['id'], 1):.4f}")
print("\nAutocorrelations of pooled OLS residuals")
for j, r in enumerate(resid_ac, start=1):
    print(f"  lag {j}: {r:.3f}")
print(f"  average: {np.mean(resid_ac):.3f}")

lagged = uhat.groupby(wage["id"]).shift(1)
print("\nFirst-order autocorrelation by year")
for s in range(2, 8):
    print(f"  year {s}: {uhat[wage['t'] == s].corr(lagged[wage['t'] == s]):.3f}")

# %% [markdown]
# สหสัมพันธ์ของ `lwage` กับค่าของปีก่อนเท่ากับ 0.9189 ค่านี้ส่วนหนึ่งมาจากตัวแปรอธิบายที่คงที่หรือเปลี่ยนแปลงช้า จึงต้องพิจารณาสหสัมพันธ์ของ residual หลังควบคุมตัวแปรดังกล่าว
#
# สหสัมพันธ์ของ residual ลดลงจาก 0.884 ที่ระยะ 1 ปี เหลือ 0.729 ที่ระยะ 6 ปี และมีค่าเฉลี่ย 0.800 ค่าที่สูงเช่นนี้อธิบายว่าเหตุใด default standard error จึงต่ำเกินไป นอกจากนี้ สหสัมพันธ์ที่ลดลงตามระยะเวลาชี้ว่า ข้อสมมติเรื่องสหสัมพันธ์เท่ากันทุกระยะเป็นเพียงการประมาณ
#
# สหสัมพันธ์ระหว่างปีที่ติดกันยังต่างกันตามปี โดยอยู่ระหว่าง 0.799 ถึง 0.915 ค่าคลาดเคลื่อนจึงอาจไม่ stationary และเป็นเหตุผลเพิ่มเติมที่ควรใช้ standard error ซึ่งไม่ขึ้นกับรูปแบบสหสัมพันธ์ที่เลือก

# %% [markdown]
# ## 1.5 ตัวประมาณค่า population-averaged
#
# ตัวประมาณค่า population-averaged (PA) หรือ pooled FGLS ใช้แบบจำลองเดียวกับ pooled OLS แต่ระบุโครงสร้างสหสัมพันธ์ของค่าคลาดเคลื่อนภายในบุคคลเพื่อเพิ่มประสิทธิภาพ ให้ $W_i$ เป็นเมทริกซ์สหสัมพันธ์ที่กำหนดใช้ (working correlation) ตัวประมาณค่าคือ
#
# $$ \hat\beta_{PA} = \Big(\sum_i X_i' \hat W_i^{-1} X_i\Big)^{-1} \sum_i X_i' \hat W_i^{-1} y_i $$
#
# รูปแบบของ $W_i$ ที่ใช้ทั่วไปมี 4 แบบ ได้แก่ independent ซึ่งให้ผลเท่ากับ pooled OLS, exchangeable ซึ่งกำหนดให้สหสัมพันธ์เท่ากันทุกคู่เวลา, AR(k) ซึ่งกำหนดให้สหสัมพันธ์ขึ้นกับระยะห่างของเวลาตามกระบวนการ autoregressive อันดับ k และ unstructured ซึ่งประมาณสหสัมพันธ์ของแต่ละคู่เวลาแยกกัน สไลด์บรรยายใช้ AR(2)
#
# ความคงเส้นคงวาของวิธีนี้ยังต้องอาศัยข้อสมมติว่าตัวแปรอธิบายไม่สัมพันธ์กับ $\alpha_i$ และต้องมีคุณสมบัติ strict exogeneity กล่าวคือ ตัวแปรอธิบายของทุกปีไม่สัมพันธ์กับค่าคลาดเคลื่อนของปีใดเลย หาก $W_i$ ระบุผิด ค่าสัมประสิทธิ์ยังคงเส้นคงวา แต่ต้องใช้ robust standard error
#
# วิธีเดียวกันนี้ใช้กับแบบจำลองไม่เชิงเส้นได้ในชื่อ generalized estimating equations (GEE) ฟังก์ชัน `gee_pa` ต่อไปนี้จึงรองรับทั้ง identity, logit และ log link โดยประมาณ $\beta$ สลับกับ $W_i$ จนค่าลู่เข้า statsmodels มีคำสั่ง `GEE` ซึ่งรองรับ exchangeable และ unstructured แต่ไม่มี AR(2) ที่ใช้ในหัวข้อนี้
#
# | Stata | Python |
# | --- | --- |
# | `xtreg lwage exp exp2 wks ed, pa corr(ar 2) vce(robust) nolog` | `gee_pa(y, X, id, t, sm.families.Gaussian(), "ar2")` |
# | `matrix list e(R)` | ค่า `R` ที่ฟังก์ชันคืน |

# %%
def gee_pa(y, X, entity, time, family, corr, tol=1e-10):
    """GEE แบบ population-averaged: corr เป็น "exchangeable", "ar2" หรือ "unstructured" """
    ids, g = np.unique(np.asarray(entity), return_inverse=True)
    t = np.asarray(time, int) - int(np.min(time))
    n_g, T, names = len(ids), t.max() + 1, list(X.columns)
    x_long, y_long = X.to_numpy(float), np.asarray(y, float)
    # จัดข้อมูลเป็นอาร์เรย์ บุคคล x เวลา โดย M เท่ากับ 1 เมื่อมีข้อมูล
    M, Y, Z = np.zeros((n_g, T)), np.zeros((n_g, T)), np.zeros((n_g, T, len(names)))
    M[g, t], Y[g, t], Z[g, t] = 1.0, y_long, x_long
    n_i = M.sum(axis=1)
    pairs = M[:, :, None] * M[:, None, :]
    b = np.asarray(sm.GLM(y_long, x_long, family=family).fit().params)
    for _ in range(200):
        mu = family.link.inverse(Z @ b)
        root_v = np.sqrt(family.variance(mu))
        r = M * (Y - mu) / root_v
        phi = (r ** 2).sum() / n_i.sum()
        cross, n_pair = r.T @ r, M.T @ M
        if corr == "exchangeable":
            rho = (r.sum(axis=1) ** 2 - (r ** 2).sum(axis=1)).sum() / (n_i * (n_i - 1)).sum() / phi
            R = np.full((T, T), rho)
        elif corr == "unstructured":
            R = cross / n_pair / phi
        else:
            # AR(2): ประมาณสหสัมพันธ์ที่ระยะ 1 และ 2 แล้วคำนวณระยะที่เหลือจากสมการ Yule-Walker
            r1, r2 = (np.trace(cross, offset=k) / np.trace(n_pair, offset=k) / phi for k in (1, 2))
            a1, a2 = r1 * (1 - r2) / (1 - r1 ** 2), (r2 - r1 ** 2) / (1 - r1 ** 2)
            lags = [1.0, r1]
            for _k in range(2, T):
                lags.append(a1 * lags[-1] + a2 * lags[-2])
            R = np.array([[lags[abs(i - j)] for j in range(T)] for i in range(T)])
        np.fill_diagonal(R, 1.0)
        W = np.where(pairs > 0, R, np.eye(T))
        W_inv = np.linalg.inv(W) * pairs
        D = (M / family.link.deriv(mu) / root_v)[:, :, None] * Z
        A = np.einsum("gti,gts,gsj->ij", D, W_inv, D)
        score = np.einsum("gti,gts,gs->gi", D, W_inv, r)
        step = np.linalg.solve(A, score.sum(axis=0))
        b = b + step
        if np.abs(step).max() < tol:
            break
    A_inv = np.linalg.inv(A)
    V = A_inv @ (score.T @ score) @ A_inv * n_g / (n_g - 1)
    return pd.Series(b, names), pd.Series(np.sqrt(np.diag(V)), names), R, pd.DataFrame(V, names, names)


X_wage = X.reset_index(drop=True)
b_pa, se_pa, R_pa, v_pa = gee_pa(wage["lwage"], X_wage, wage["id"], wage["t"], sm.families.Gaussian(), "ar2")
show(coef_table(b_pa, se_pa, b_pa.index), "Population-averaged estimator, AR(2) working correlation, robust standard errors")
joint_test(b_pa, v_pa, xvars)
print("\nEstimated working correlation, first column:", np.round(R_pa[:, 0], 4))

# %% [markdown]
# ตารางผลใช้ค่าสถิติ z และการแจกแจงปกติ เพราะการอนุมานของวิธีนี้อาศัยจำนวนบุคคลขนาดใหญ่ ค่าสัมประสิทธิ์ตีความเช่นเดียวกับ pooled OLS และต่างจากผลของ Stata ในทศนิยมตำแหน่งที่ 6 หรือ 7 เนื่องจาก 2 โปรแกรมใช้เกณฑ์หยุดการคำนวณซ้ำต่างกัน ด้วยเหตุผลเดียวกัน ค่าสถิติ Wald ซึ่งเท่ากับ 873.29 จึงต่างจากค่า 873.28 ของ Stata ในทศนิยมตำแหน่งที่ 2
#
# ค่าสัมประสิทธิ์ของ `exp` เพิ่มจาก 0.0447 ใน pooled OLS เป็น 0.0719 และของ `ed` เพิ่มจาก 0.0760 เป็น 0.0905 ส่วนค่าสัมประสิทธิ์ของ `wks` ไม่แตกต่างจากศูนย์อย่างมีนัยสำคัญทางสถิติที่ระดับ 0.05 หากข้อสมมติเรื่องตัวแปรอธิบายเป็นจริง ทั้ง 2 วิธีควรให้ค่าใกล้กัน ความแตกต่างที่พบจึงเป็นสัญญาณว่าผลเฉพาะบุคคลอาจสัมพันธ์กับตัวแปรอธิบาย
#
# standard error ของ `exp`, `exp2` และ `wks` ต่ำกว่าค่าของ pooled OLS แต่ของ `ed` สูงกว่าเล็กน้อย คือ 0.0060 เทียบกับ 0.0052 การระบุโครงสร้างสหสัมพันธ์จึงมิได้ลด standard error ของตัวแปรทุกตัวเสมอไป
#
# เมทริกซ์สหสัมพันธ์ที่ประมาณได้ลดลงจาก 0.897 ที่ระยะ 1 ปี เหลือ 0.634 ที่ระยะ 6 ปี หัวข้อ 1.8 แสดงกราฟเปรียบเทียบค่านี้กับสหสัมพันธ์ของ residual จาก pooled OLS และกับค่าคงที่ตามแบบจำลอง random effects

# %% [markdown]
# ## 1.6 ตัวประมาณค่า within (fixed effects) และ LSDV
#
# แบบจำลอง fixed effects (FE) ยอมให้ผลเฉพาะบุคคล $\alpha_i$ สัมพันธ์กับตัวแปรอธิบายได้ ตัวประมาณค่า within กำจัด $\alpha_i$ โดยลบค่าเฉลี่ยของแต่ละบุคคลออกจากทุกตัวแปร แล้วประมาณค่าด้วย OLS
#
# $$ y_{it} - \bar y_i = (x_{it} - \bar x_i)'\beta + (\varepsilon_{it} - \bar\varepsilon_i) $$
#
# ข้อสมมติสำคัญคือ strict exogeneity กล่าวคือ $E[\varepsilon_{it}\mid \alpha_i, x_{i1},\dots,x_{iT}] = 0$ ซึ่งไม่ยอมให้ค่าคลาดเคลื่อนในปีหนึ่งส่งผลต่อตัวแปรอธิบายในปีอื่น วิธีนี้ควบคุมได้เฉพาะปัจจัยที่คงที่ตามเวลา ส่วนปัจจัยที่เปลี่ยนแปลงตามเวลาและไม่ได้อยู่ในสมการยังทำให้เกิดความเอนเอียงได้
#
# ตัวแปรที่ไม่เปลี่ยนแปลงตามเวลา เช่น `ed` มีค่า $x_{it}-\bar x_i$ เท่ากับศูนย์ทุกค่าสังเกต ค่าสัมประสิทธิ์ของตัวแปรดังกล่าวจึงระบุไม่ได้ (not identified)
#
# least-squares dummy variables (LSDV) เป็นอีกวิธีหนึ่งในการคำนวณตัวประมาณค่าเดียวกัน โดยใส่ตัวแปรหุ่นของบุคคลทุกคนใน OLS ค่าสัมประสิทธิ์ที่ได้เท่ากับวิธี within แต่ความเท่ากันนี้ไม่เกิดกับแบบจำลองไม่เชิงเส้นทั่วไป
#
# | Stata | Python |
# | --- | --- |
# | `xtreg lwage exp exp2 wks ed, fe vce(cluster id)` | `PanelOLS(y, X, entity_effects=True).fit(cov_type="clustered", ...)` |
# | `areg lwage exp exp2 wks ed, absorb(id) vce(cluster id)` | OLS กับตัวแปรหุ่นของ `id` และ `PanelOLS(...).fit(auto_df=False, count_effects=True, ...)` |
#
# Stata รายงานค่าคงที่ของ FE โดยบวกค่าเฉลี่ยรวมกลับเข้าไปในตัวแปรที่ลบค่าเฉลี่ยแล้ว เซลล์ต่อไปจึงประมาณค่าด้วย `PanelOLS` และด้วย OLS กับตัวแปรที่แปลงตามวิธีดังกล่าว เพื่อให้ได้ค่าคงที่และ standard error ตามรูปแบบของ Stata
#
# Stata รายงาน $R^2$ ของแบบจำลองพาเนล 3 ค่า แต่ละค่าเป็นกำลังสองของสหสัมพันธ์
#
# $$ R^2_{W} = \mathrm{Cor}^2\big(\tilde y_{it}, \tilde x_{it}'\hat\beta\big), \quad R^2_{B} = \mathrm{Cor}^2\big(\bar y_i, \bar x_i'\hat\beta\big), \quad R^2_{O} = \mathrm{Cor}^2\big(y_{it}, x_{it}'\hat\beta\big) $$
#
# โดย $\tilde y_{it}$ และ $\tilde x_{it}$ คือค่าที่ลบค่าเฉลี่ยของบุคคลแล้ว คุณสมบัติ `rsquared_between` และ `rsquared_overall` ของ linearmodels ใช้นิยามอื่น จึงให้ค่าต่างจาก Stata บทนี้ใช้ฟังก์ชัน `r2_stata` ซึ่งคำนวณตามนิยามข้างต้น

# %%
def r2_stata(b, cols):
    """R-squared แบบ within, between และ overall ตามนิยามของ Stata"""
    fit = pd.Series(wage[cols].to_numpy(float) @ np.asarray(b, float), index=wage.index)
    by = wage["id"]
    parts = {
        "within": (wage["lwage"] - wage["lwage"].groupby(by).transform("mean"), fit - fit.groupby(by).transform("mean")),
        "between": (wage["lwage"].groupby(by).mean(), fit.groupby(by).mean()),
        "overall": (wage["lwage"], fit),
    }
    return {k: np.corrcoef(u, v)[0, 1] ** 2 for k, (u, v) in parts.items()}


def show_r2(b, cols):
    print("R-squared: " + ", ".join(f"{k} = {v:.4f}" for k, v in r2_stata(b, cols).items()))


n_obs, T = len(wage), 7
fe = PanelOLS(y, panel[xvary], entity_effects=True).fit(**cluster)
fe_iid = PanelOLS(y, panel[xvary], entity_effects=True).fit()

# OLS กับตัวแปรที่ลบค่าเฉลี่ยของบุคคลและบวกค่าเฉลี่ยรวมกลับ
means = wage.groupby("id")[["lwage"] + xvars].transform("mean")
grand = wage[["lwage"] + xvars].mean()
demeaned = wage[["lwage"] + xvars] - means + grand
fe_ols = ols_cluster(demeaned["lwage"], sm.add_constant(demeaned[xvary]), wage["id"])
show(coef_table(fe_ols.params, fe_ols.bse, ["const"] + xvary, df=G - 1), "Fixed effects (within), cluster-robust standard errors")
joint_test(fe_ols.params, fe_ols.cov_params(), xvary, df=G - 1)
show_r2(fe.params, xvary)
print("PanelOLS coefficients:", fe.params.round(7).to_dict())

# ส่วนประกอบความแปรปรวนของแบบจำลอง FE
sigma2_e = fe.resids.pow(2).sum() / (n_obs - G - len(xvary))
person = wage.groupby("id")[["lwage"] + xvars].mean()
alpha_hat = person["lwage"] - person[xvary].to_numpy() @ fe.params.to_numpy()
sigma_u_fe = alpha_hat.std()
print(f"sigma_u = {sigma_u_fe:.4f}, sigma_e = {np.sqrt(sigma2_e):.4f}, "
      f"rho = {sigma_u_fe ** 2 / (sigma_u_fe ** 2 + sigma2_e):.4f}")
fitted_i = person[xvary].to_numpy() @ fe.params.to_numpy()
fitted_it = wage[xvary].to_numpy() @ fe.params.to_numpy()
print(f"corr(u_i, xb) = {np.corrcoef(wage['id'].map(alpha_hat), fitted_it)[0, 1]:.4f}")

# LSDV: ค่าสัมประสิทธิ์จาก OLS กับตัวแปรหุ่น 595 ตัว และ standard error ที่นับตัวแปรหุ่นเป็นพารามิเตอร์
dummies = pd.get_dummies(wage["id"], dtype=float).to_numpy()
X_lsdv = np.column_stack([wage[xvary].to_numpy(float), dummies])
b_lsdv = np.linalg.solve(X_lsdv.T @ X_lsdv, X_lsdv.T @ wage["lwage"].to_numpy())
e_lsdv = wage["lwage"].to_numpy() - X_lsdv @ b_lsdv
lsdv = PanelOLS(y, panel[xvary], entity_effects=True).fit(auto_df=False, count_effects=True, **cluster)
lsdv_scale = lsdv.std_errors["exp"] / fe_ols.bse["exp"]  # อัตราส่วนของตัวปรับขนาดตัวอย่าง
show(coef_table(np.append(b_lsdv[:3], fe_ols.params["const"]), np.append(lsdv.std_errors, lsdv_scale * fe_ols.bse["const"]),
                xvary + ["const"], df=G - 1), "LSDV, cluster-robust standard errors")
joint_test(lsdv.params, lsdv.cov, xvary, df=G - 1)
print(f"LSDV R-squared = {1 - e_lsdv @ e_lsdv / ((wage['lwage'] - wage['lwage'].mean()) ** 2).sum():.4f}")

# %% [markdown]
# ค่าสัมประสิทธิ์ของ `exp` จากวิธี within เท่ากับ 0.1138 ซึ่งมากกว่าค่าของ pooled OLS (0.0447) ประมาณ 2.5 เท่า ส่วนค่าของ `wks` ลดลงเหลือ 0.0008 และไม่แตกต่างจากศูนย์อย่างมีนัยสำคัญทางสถิติที่ระดับ 0.05 (p-value 0.337) ค่าสัมประสิทธิ์ของ `ed` ไม่ปรากฏ เนื่องจากตัวแปรนี้คงที่ตามเวลา
#
# การตีความค่าสัมประสิทธิ์ของ `exp` ต้องใช้ความระมัดระวัง เนื่องจากประสบการณ์ของทุกคนเพิ่มปีละ 1 ปี ค่าสัมประสิทธิ์นี้จึงรวมผลของประสบการณ์กับการเพิ่มขึ้นของค่าจ้างทั่วไปตามเวลาไว้ด้วยกัน ค่าเฉลี่ยของ `lwage` เพิ่มจาก 6.375 ในปีแรกเป็น 6.951 ในปีที่ 7 ซึ่งคิดเป็นประมาณ 0.096 ต่อปี แบบจำลองนี้ไม่ได้ควบคุมผลของเวลา ค่า 0.1138 จึงไม่ใช่ผลตอบแทนของประสบการณ์เพียงอย่างเดียว
#
# $R^2$ within เท่ากับ 0.6566 หมายความว่า แบบจำลองสามารถอธิบายความผันแปรของลอการิทึมค่าจ้างภายในบุคคลได้ประมาณร้อยละ 66 ทั้งนี้ ค่านี้รวมแนวโน้มเวลาไว้ด้วย เพราะ `exp` ของทุกคนเพิ่มขึ้นปีละ 1 ปี ส่วน $R^2$ between และ overall มีค่าเพียง 0.0276 และ 0.0476 เพราะวิธี within เลือกค่าสัมประสิทธิ์จากความผันแปรภายในบุคคลเท่านั้น และแบบจำลองไม่มีตัวแปร `ed` ค่าพยากรณ์จึงอธิบายความแตกต่างของค่าจ้างระหว่างบุคคลได้น้อย ค่า rho เท่ากับ 0.9789 แสดงว่าความแปรปรวนของค่าคลาดเคลื่อนรวมเกือบทั้งหมดมาจากผลเฉพาะบุคคล และสหสัมพันธ์ระหว่างผลเฉพาะบุคคลกับค่าพยากรณ์เท่ากับ -0.9107 ซึ่งไม่สอดคล้องกับข้อสมมติของ random effects
#
# LSDV ให้ค่าสัมประสิทธิ์เท่ากับวิธี within แต่ standard error ของ `exp` เท่ากับ 0.0044 แทนที่จะเป็น 0.0040 เนื่องจาก LSDV นับตัวแปรหุ่น 595 ตัวเป็นพารามิเตอร์ในตัวปรับขนาดตัวอย่าง สำหรับพาเนลสั้น Cameron and Trivedi (2009) แนะนำให้ใช้ standard error จากวิธี within นอกจากนี้ $R^2$ ของ LSDV เท่ากับ 0.9068 เพราะรวมส่วนที่ตัวแปรหุ่นอธิบายไว้ด้วย จึงเปรียบเทียบกับ $R^2$ within โดยตรงไม่ได้
#
# หากใช้คำสั่ง `regress` กับ `i.id` ใน Stata ตามสไลด์บรรยาย (ไฟล์ PDF) หน้า 24 ผลลัพธ์แสดงค่าสัมประสิทธิ์ของ `ed` เท่ากับ 0.1022 ค่านี้เกิดจากการที่โปรแกรมตัดตัวแปรหุ่นของบุคคลออกเพิ่มอีก 1 ตัวเพื่อแก้ปัญหา collinearity จึงไม่ใช่ค่าประมาณผลของการศึกษา

# %% [markdown]
# ## 1.7 ตัวประมาณค่า between
#
# ตัวประมาณค่า between (BE) ใช้เฉพาะความแตกต่างระหว่างบุคคล โดยถดถอยค่าเฉลี่ยของตัวแปรตามบนค่าเฉลี่ยของตัวแปรอธิบาย ซึ่งมีค่าสังเกต 1 ค่าต่อบุคคล 1 คน
#
# $$ \bar y_i = \alpha + \bar x_i'\beta + (\alpha_i - \alpha + \bar\varepsilon_i) $$
#
# ความคงเส้นคงวาต้องอาศัยข้อสมมติว่า $\alpha_i$ ไม่สัมพันธ์กับ $\bar x_i$ เช่นเดียวกับ pooled OLS และ random effects ในทางปฏิบัติมีการใช้วิธีนี้น้อย เพราะ random effects มีประสิทธิภาพมากกว่าเมื่อข้อสมมติของแบบจำลองเป็นจริง อย่างไรก็ดี ผลของวิธีนี้ช่วยให้เข้าใจว่าความแตกต่างระหว่างบุคคลให้ข้อมูลอย่างไร
#
# default standard error ต้องอาศัยข้อสมมติว่าค่าคลาดเคลื่อนมีความแปรปรวนคงที่ Stata ไม่มีตัวเลือก robust สำหรับคำสั่งนี้ สไลด์บรรยายจึงใช้ bootstrap ที่สุ่มบุคคลแบบใส่คืน 400 รอบ เซลล์ต่อไปใช้จำนวนรอบเท่ากัน แต่ชุดเลขสุ่มต่างจาก Stata ค่าที่ได้จึงใกล้เคียงแต่ไม่เท่ากัน
#
# | Stata | Python |
# | --- | --- |
# | `xtreg lwage exp exp2 wks ed, be` | `BetweenOLS(y, X).fit()` |
# | `xtreg ..., be vce(boot, reps(400) seed(10101) nodots)` | วนซ้ำ OLS กับค่าเฉลี่ยของบุคคลที่สุ่มแบบใส่คืน |

# %%
N_BOOT = 400  # จำนวนรอบเท่ากับสไลด์บรรยาย

be = BetweenOLS(y, X).fit()
show(coef_table(be.params, be.std_errors, X.columns, df=G - 5), "Between estimator, default standard errors")
joint_test(be.params, be.cov, xvars, df=G - 5)
show_r2(be.params[xvars], xvars)
sigma2_b = be.resids.pow(2).sum() / (G - 5)
print(f"sd(u_i + avg(e_i)) = {np.sqrt(sigma2_b):.6f}")

rng = np.random.default_rng(10101)
xm, ym = sm.add_constant(person[xvars]).to_numpy(), person["lwage"].to_numpy()
draws = np.array([np.linalg.lstsq(xm[pick], ym[pick], rcond=None)[0]
                  for pick in (rng.integers(0, G, G) for _ in range(N_BOOT))])
show(coef_table(be.params, draws.std(axis=0, ddof=1), X.columns), "Between estimator, bootstrap standard errors", digits=6)

# %% [markdown]
# ค่าสัมประสิทธิ์ของ `ed` จากวิธี between เท่ากับ 0.0738 ซึ่งใกล้เคียงกับ pooled OLS (0.0760) และค่าของ `exp` เท่ากับ 0.0382 ซึ่งต่ำกว่าวิธี within มาก ความแตกต่างนี้มีคำอธิบายที่เป็นไปได้ กล่าวคือ การเปรียบเทียบคนที่มีประสบการณ์ต่างกันในช่วงเวลาเดียวกันเป็นการเปรียบเทียบบุคคลที่อยู่ในรุ่นเกิด (cohort) ต่างกัน ขณะที่วิธี within ใช้การเปลี่ยนแปลงค่าจ้างของบุคคลเดิม ซึ่งรวมการเพิ่มขึ้นของค่าจ้างทั่วไปตามเวลาไว้ด้วย
#
# ค่า $R^2$ between เท่ากับ 0.3264 หมายความว่า แบบจำลองอธิบายความแตกต่างของลอการิทึมค่าจ้างเฉลี่ยระหว่างบุคคลได้ประมาณร้อยละ 33 ส่วนค่า 0.3247 คือส่วนเบี่ยงเบนมาตรฐานของค่าคลาดเคลื่อนในสมการ between หรือ $\hat\sigma_B$ ซึ่งใช้ในหัวข้อ 1.8
#
# standard error จาก bootstrap สูงกว่า default standard error เล็กน้อยสำหรับตัวแปรทุกตัว ลักษณะนี้สอดคล้องกับความแปรปรวนที่ไม่คงที่ แต่ความแตกต่างไม่มากพอที่จะเปลี่ยนข้อสรุปเรื่องนัยสำคัญทางสถิติ ทั้งนี้ ตัวเลขทศนิยมจะเปลี่ยนไปตาม seed ที่ใช้

# %% [markdown]
# ## 1.8 ตัวประมาณค่า random effects
#
# แบบจำลอง random effects (RE) กำหนดให้ $\alpha_i$ เป็นตัวแปรสุ่มที่ไม่สัมพันธ์กับตัวแปรอธิบาย มีความแปรปรวน $\sigma_\alpha^2$ และเป็นอิสระจาก $\varepsilon_{it}$ ซึ่งมีความแปรปรวน $\sigma_\varepsilon^2$ ตัวประมาณค่า RE คือ FGLS ซึ่งคำนวณได้จาก OLS กับตัวแปรที่ลบค่าเฉลี่ยของบุคคลออกบางส่วน
#
# $$ y_{it} - \hat\theta\bar y_i = (1-\hat\theta)\alpha + (x_{it} - \hat\theta\bar x_i)'\beta + v_{it}, \qquad \hat\theta = 1 - \sqrt{\frac{\hat\sigma_\varepsilon^2}{T\hat\sigma_\alpha^2 + \hat\sigma_\varepsilon^2}} $$
#
# หาก $\hat\theta$ เท่ากับ 0 ผลจะเท่ากับ pooled OLS และหาก $\hat\theta$ เข้าใกล้ 1 ผลจะเข้าใกล้วิธี within ส่วนประกอบความแปรปรวนประมาณจาก $\hat\sigma_\varepsilon^2$ ของวิธี within และ $\hat\sigma_B^2$ ซึ่งเป็นความแปรปรวนของ residual จากวิธี between
#
# $$ \hat\sigma_\alpha^2 = \hat\sigma_B^2 - \hat\sigma_\varepsilon^2 / T, \qquad \hat\rho = \frac{\hat\sigma_\alpha^2}{\hat\sigma_\alpha^2+\hat\sigma_\varepsilon^2} $$
#
# ข้อดีของ RE คือประมาณค่าสัมประสิทธิ์ของตัวแปรที่คงที่ตามเวลาได้ และมีประสิทธิภาพมากกว่า FE เมื่อข้อสมมติเป็นจริง ข้อจำกัดคือ ตัวประมาณค่าไม่คงเส้นคงวาหาก $\alpha_i$ สัมพันธ์กับตัวแปรอธิบาย
#
# | Stata | Python |
# | --- | --- |
# | `xtreg lwage exp exp2 wks ed, re vce(cluster id) theta` | `RandomEffects(y, X).fit(...)` หรือ OLS กับตัวแปรที่แปลงด้วย $\hat\theta$ |
#
# Stata ใช้ชื่อ `sigma_u` แทน $\sigma_\alpha$ และ `sigma_e` แทน $\sigma_\varepsilon$ เซลล์ต่อไปคำนวณตามสูตรข้างต้นทีละขั้น เพื่อให้เห็นที่มาของ `theta` และ `rho` ส่วน `RandomEffects` ของ linearmodels บางรุ่นใช้องศาเสรีของ $\hat\sigma_\varepsilon^2$ ต่างจาก Stata จึงอาจต่างกันในทศนิยมตำแหน่งที่ 4 หรือหลังจากนั้น

# %%
sigma2_u = max(0.0, sigma2_b - sigma2_e / T)
theta = 1 - np.sqrt(sigma2_e / (T * sigma2_u + sigma2_e))
rho = sigma2_u / (sigma2_u + sigma2_e)

quasi_y = wage["lwage"] - theta * means["lwage"]
quasi_X = wage[xvars] - theta * means[xvars]
quasi_X.insert(0, "const", 1 - theta)
re_rob = ols_cluster(quasi_y, quasi_X, wage["id"])
re_iid = sm.OLS(quasi_y, quasi_X).fit()
b_re = re_rob.params

show(coef_table(b_re, re_rob.bse, quasi_X.columns), "Random effects (GLS), cluster-robust standard errors")
joint_test(b_re, re_rob.cov_params(), xvars)
show_r2(b_re[xvars], xvars)
print(f"sigma_u = {np.sqrt(sigma2_u):.4f}, sigma_e = {np.sqrt(sigma2_e):.4f}, rho = {rho:.4f}, theta = {theta:.4f}")
print(f"sd of the residuals in the transformed equation = {np.sqrt(re_iid.scale):.4f}")

re_lm = RandomEffects(y, X).fit(**cluster)
print(f"RandomEffects of linearmodels: theta = {re_lm.theta.iloc[0, 0]:.4f}, "
      f"exp = {re_lm.params['exp']:.4f}, ed = {re_lm.params['ed']:.4f}")

# %% [markdown]
# ค่า `sigma_u` เท่ากับ 0.3195 มากกว่า `sigma_e` ซึ่งเท่ากับ 0.1522 ประมาณ 2 เท่า ค่า `rho` เท่ากับ 0.8151 หมายความว่า ประมาณร้อยละ 82 ของความแปรปรวนของค่าคลาดเคลื่อนรวมมาจากผลเฉพาะบุคคล ค่านี้ใกล้เคียงกับค่าเฉลี่ยของสหสัมพันธ์ของ residual ในหัวข้อ 1.4 ซึ่งเท่ากับ 0.800
#
# ค่า `sigma_u` และ `rho` ของ RE ต่ำกว่าผลของวิธี within ในหัวข้อ 1.6 ซึ่งให้ `sigma_u` เท่ากับ 1.0362 และ `rho` เท่ากับ 0.9789 เนื่องจากวิธี within คำนวณผลเฉพาะบุคคลจากค่าเฉลี่ยของแต่ละคนด้วยค่าสัมประสิทธิ์ของ FE ผลเฉพาะบุคคลจึงรวมผลของ `ed` และความแตกต่างระหว่างบุคคลที่ค่าสัมประสิทธิ์ของ FE อธิบายไม่ได้ ส่วนวิธี RE คำนวณจาก residual ของวิธี between ซึ่งควบคุม `ed` แล้ว
#
# ค่า `theta` เท่ากับ 0.8228 แสดงว่าการแปลงตัวแปรลบค่าเฉลี่ยของบุคคลออกประมาณร้อยละ 82 ของค่าเต็ม ค่าสัมประสิทธิ์ของ `exp` จึงเท่ากับ 0.0889 ซึ่งใกล้ค่าของวิธี within (0.1138) มากกว่าค่าของ pooled OLS (0.0447)
#
# ค่าสัมประสิทธิ์ของ `ed` เท่ากับ 0.1117 ภายใต้ข้อสมมติของ RE ค่านี้หมายความว่า การศึกษาที่เพิ่มขึ้น 1 ปีสัมพันธ์กับค่าจ้างที่สูงขึ้นประมาณร้อยละ 11 อย่างไรก็ตาม ข้อสมมติว่าการศึกษาไม่สัมพันธ์กับความสามารถที่สังเกตไม่ได้มีความเป็นไปได้น้อย การประมาณค่าได้จึงมิได้หมายความว่าค่าที่ได้เป็นผลเชิงสาเหตุ

# %%
fig, ax = plt.subplots(figsize=(7, 4))
lags = np.arange(1, 7)
ax.plot(lags, resid_ac, marker="o", color="black", label="Pooled OLS residuals")
ax.plot(lags, R_pa[1:, 0], marker="s", color="steelblue", label="AR(2) working correlation")
ax.axhline(rho, color="darkorange", linestyle="--", label="Random effects (constant)")
ax.set(title="Error correlation by lag length", xlabel="Lag (years)", ylabel="Correlation", ylim=(0.5, 1.0))
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# กราฟแสดงว่าสหสัมพันธ์ของ residual จาก pooled OLS ลดลงตามระยะเวลา แบบจำลอง AR(2) ให้ค่าใกล้เคียงที่ระยะ 1 ถึง 3 ปี แต่ลดลงเร็วกว่าในระยะที่ยาวขึ้น โดยที่ระยะ 6 ปีมีค่า 0.634 เทียบกับ 0.729 ของ residual ส่วนค่าของ random effects คงที่ที่ 0.815 จึงต่ำกว่าสหสัมพันธ์ของ residual ที่ระยะ 1 และ 2 ปี และสูงกว่าที่ระยะ 4 ถึง 6 ปี โครงสร้างทั้ง 2 แบบเป็นเพียงการประมาณ การอนุมานจึงควรใช้ standard error ที่ไม่ขึ้นกับโครงสร้างที่เลือก

# %% [markdown]
# ## 1.9 ตัวประมาณค่า first differences
#
# ตัวประมาณค่า first differences (FD) กำจัด $\alpha_i$ ด้วยการลบค่าของปีก่อนหน้าแทนการลบค่าเฉลี่ย
#
# $$ y_{it} - y_{i,t-1} = (x_{it} - x_{i,t-1})'\beta + (\varepsilon_{it} - \varepsilon_{i,t-1}), \qquad t = 2,\dots,T $$
#
# วิธีนี้ต้องอาศัยข้อสมมติว่า $\varepsilon_{it}-\varepsilon_{i,t-1}$ ไม่สัมพันธ์กับ $x_{it}-x_{i,t-1}$ ซึ่งอ่อนกว่า strict exogeneity ของวิธี within เมื่อ $T$ เท่ากับ 2 ทั้ง 2 วิธีให้ผลเท่ากัน เมื่อ $T$ มากกว่า 2 วิธี within มีประสิทธิภาพมากกว่าหาก $\varepsilon_{it}$ เป็น iid ส่วน FD มีประสิทธิภาพมากกว่าหาก $\varepsilon_{it}$ เป็น random walk
#
# | Stata | Python |
# | --- | --- |
# | `regress D.(lwage exp exp2 wks ed), vce(cluster id) noconstant` | `FirstDifferenceOLS(y, X).fit(...)` |
#
# สมการไม่มีค่าคงที่ เพราะค่าคงที่ในสมการผลต่างมีความหมายเท่ากับแนวโน้มเวลาเชิงเส้นในสมการเดิม และในข้อมูลชุดนี้ผลต่างของ `exp` เท่ากับ 1 ทุกค่าสังเกต จึงใส่ค่าคงที่พร้อมกับ `exp` ไม่ได้

# %%
fd = FirstDifferenceOLS(y, panel[xvary]).fit(**cluster)
show(coef_table(fd.params, fd.std_errors, xvary, df=G - 1), "First differences, cluster-robust standard errors")
joint_test(fd.params, fd.cov, xvary, df=G - 1)
print(f"N = {int(fd.nobs)}, R-squared = {fd.rsquared:.4f}")

# %% [markdown]
# ค่าสัมประสิทธิ์ของ `exp` เท่ากับ 0.1171 ใกล้เคียงกับวิธี within (0.1138) ส่วนของ `wks` เปลี่ยนเครื่องหมายเป็นลบ แต่มีขนาดเล็กมากและไม่แตกต่างจากศูนย์อย่างมีนัยสำคัญทางสถิติที่ระดับ 0.05 (p-value 0.820) จึงไม่ควรตีความเครื่องหมายดังกล่าว จำนวนค่าสังเกตลดลงเหลือ 3,570 เพราะปีแรกของแต่ละคนไม่มีค่าก่อนหน้า ค่า R-squared เท่ากับ 0.2209 คำนวณจากสมการผลต่างที่ไม่มีค่าคงที่ จึงเปรียบเทียบกับ R-squared ของวิธีอื่นโดยตรงไม่ได้
#
# ข้อจำกัดของวิธี FD คือ การหาผลต่างอาจทำให้ความคลาดเคลื่อนในการวัดตัวแปรอธิบายมีสัดส่วนสูงขึ้นเมื่อเทียบกับความผันแปรที่แท้จริง และค่าประมาณของ `exp` ยังรวมแนวโน้มเวลาไว้เช่นเดียวกับวิธี within
#
# หาก strict exogeneity เป็นจริง วิธี within และ FD ควรให้ค่าใกล้กันในตัวอย่างขนาดใหญ่ ความใกล้เคียงที่พบจึงสอดคล้องกับข้อสมมติ แต่ไม่ได้พิสูจน์ว่าข้อสมมติเป็นจริง

# %% [markdown]
# ## 1.10 การเปรียบเทียบตัวประมาณค่า
#
# ตารางต่อไปรวมผลของตัวประมาณค่าเชิงเส้นทุกแบบ โดยแถวแรกของแต่ละตัวแปรคือค่าสัมประสิทธิ์ และแถวที่ 2 คือ standard error คอลัมน์ที่ลงท้ายด้วย `_rob` ใช้ cluster-robust standard error (Stata: `estimates table`)

# %%
# standard error แบบ default ของ FE รวมค่าคงที่ โดยหักจำนวนผลเฉพาะบุคคลออกจากองศาเสรี
se_fe = sm.OLS(demeaned["lwage"], sm.add_constant(demeaned[xvary])).fit().bse * np.sqrt((n_obs - 4) / (n_obs - G - 3))
columns = {
    "OLS_rob": (pooled.params, pooled.std_errors),
    "PA_AR2": (b_pa, se_pa),
    "BE": (be.params, be.std_errors),
    "FE": (fe_ols.params, se_fe),
    "FE_rob": (fe_ols.params, fe_ols.bse),
    "RE": (re_iid.params, re_iid.bse),
    "RE_rob": (b_re, re_rob.bse),
    "FD_rob": (fd.params, fd.std_errors),
}
rows = {}
for v in xvars + ["const"]:
    rows[(v, "b")] = {c: b.get(v, np.nan) for c, (b, s) in columns.items()}
    rows[(v, "se")] = {c: s.get(v, np.nan) for c, (b, s) in columns.items()}
comparison = pd.DataFrame(rows).T
print(comparison.to_string(float_format=lambda v: f"{v:.4f}", na_rep=""))

print("\nR-squared by estimator")
print(pd.DataFrame({"BE": r2_stata(be.params[xvars], xvars), "FE": r2_stata(fe.params, xvary),
                    "RE": r2_stata(b_re[xvars], xvars)}).round(4).to_string())

mean_exp = wage["exp"].mean()
print(f"\nMarginal effect of experience at exp = {mean_exp:.2f} and turning point (years)")
for name in ("OLS_rob", "BE", "FE", "RE", "FD_rob"):
    b = columns[name][0]
    print(f"  {name:8s} {b['exp'] + 2 * b['exp2'] * mean_exp:7.4f}   {-b['exp'] / (2 * b['exp2']):6.1f}")
print(f"\nCorrelation between exp and ed: {wage['exp'].corr(wage['ed']):.4f}")

# %% [markdown]
# ค่าสัมประสิทธิ์ของ `ed` เรียงจากต่ำไปสูงได้ดังนี้ between 0.0738, pooled OLS 0.0760, population-averaged 0.0905 และ random effects 0.1117 การจัดลำดับค่าของแต่ละวิธีล่วงหน้าจากความเอนเอียงที่เกิดจากความสามารถซึ่งสังเกตไม่ได้เพียงอย่างเดียวจึงทำได้ยาก เนื่องจากค่าสัมประสิทธิ์ของ `ed` ยังขึ้นกับค่าสัมประสิทธิ์ของตัวแปรอื่นในแบบจำลองด้วย
#
# เหตุที่ RE ให้ค่าของ `ed` สูงกว่าวิธีอื่นเกี่ยวข้องกับสหสัมพันธ์ระหว่าง `ed` กับ `exp` ซึ่งเท่ากับ -0.2182 ในตัวอย่างนี้ผู้ที่มีประสบการณ์มากมักมีการศึกษาน้อยกว่า เมื่อ RE ให้ค่าสัมประสิทธิ์ของ `exp` สูงขึ้นตามความผันแปรภายในบุคคล ค่าสัมประสิทธิ์ของ `ed` จึงปรับสูงขึ้นด้วยเพื่ออธิบายความแตกต่างของค่าจ้างระหว่างบุคคล
#
# RE เป็นค่าเฉลี่ยถ่วงน้ำหนักของวิธี within และ between ในรูปเมทริกซ์ ค่าสัมประสิทธิ์รายตัวจึงไม่จำเป็นต้องอยู่ระหว่างค่าของ 2 วิธีนี้ ดังจะเห็นได้จาก `exp2` ซึ่ง between ให้ค่า -0.0006 within ให้ค่า -0.0004 แต่ RE ให้ค่า -0.0008
#
# standard error แบบ cluster-robust ของ FE และ RE สูงกว่า default standard error เช่น `exp` ของ FE เพิ่มจาก 0.0025 เป็น 0.0040 ชี้ว่า $\varepsilon_{it}$ อาจยังสัมพันธ์กันตามเวลาหรือมีความแปรปรวนไม่คงที่แม้กำจัด $\alpha_i$ แล้ว จึงควรรายงาน cluster-robust standard error กับทุกวิธี ทั้งนี้ ความผันแปรภายในบุคคลที่น้อยมีแนวโน้มทำให้ standard error ของ FE สูงขึ้น แต่ในข้อมูลชุดนี้ค่าของ FE ต่ำกว่า pooled OLS เพราะการกำจัด $\alpha_i$ ลดความแปรปรวนของค่าคลาดเคลื่อนลงมาก
#
# default standard error ของ `ed` จาก RE เท่ากับ 0.0061 สูงกว่าค่าจาก BE ซึ่งเท่ากับ 0.0049 แม้ RE ควรมีประสิทธิภาพมากกว่าเมื่อข้อสมมติเป็นจริง สาเหตุคือส่วนเบี่ยงเบนมาตรฐานของ residual ในสมการที่แปลงแล้วเท่ากับ 0.1907 ซึ่งสูงกว่า `sigma_e` ที่เท่ากับ 0.1522 ผลนี้เป็นข้อบ่งชี้ว่าข้อสมมติของ RE ไม่สอดคล้องกับข้อมูล
#
# ผลส่วนเพิ่มของประสบการณ์ที่ค่าเฉลี่ย 19.85 ปีเท่ากับ 0.0163 สำหรับ pooled OLS และ 0.0969 สำหรับ FE ค่าหลังนี้ใกล้เคียงกับการเพิ่มขึ้นเฉลี่ยของ `lwage` ในตัวอย่าง ซึ่งเท่ากับประมาณ 0.096 ต่อปี จุดที่ค่าจ้างสูงสุดตามสมการ pooled OLS และ BE อยู่ที่ประมาณ 31 ปีและ 30 ปีตามลำดับ ส่วนของ RE, FD และ FE อยู่ที่ประมาณ 58, 110 และ 134 ปี ซึ่งเกินค่าสูงสุดของประสบการณ์ในข้อมูลที่ 51 ปี เส้นค่าจ้างภายในบุคคลจึงเพิ่มขึ้นตลอดช่วงที่สังเกตได้ และไม่ควรตีความจุดสูงสุดของ FE ในทางเศรษฐศาสตร์

# %% [markdown]
# ## 1.11 การเลือกระหว่าง fixed effects กับ random effects
#
# การทดสอบ Hausman เปรียบเทียบตัวประมาณค่า 2 ตัว ภายใต้สมมติฐานหลัก $\alpha_i$ ไม่สัมพันธ์กับตัวแปรอธิบาย ทั้ง FE และ RE คงเส้นคงวา และ RE มีประสิทธิภาพมากกว่า ภายใต้สมมติฐานทางเลือก เฉพาะ FE ที่คงเส้นคงวา ค่าสถิติทดสอบคือ
#
# $$ H = (\hat\beta_{FE}-\hat\beta_{RE})'\big[\hat V(\hat\beta_{FE}) - \hat V(\hat\beta_{RE})\big]^{-1}(\hat\beta_{FE}-\hat\beta_{RE}) \;\overset{a}{\sim}\; \chi^2(K_1) $$
#
# โดย $K_1$ คือจำนวนตัวแปรที่เปลี่ยนแปลงตามเวลา ในที่นี้เท่ากับ 3 ตัว สูตรนี้ใช้ได้เมื่อ RE มีประสิทธิภาพเต็มที่ภายใต้สมมติฐานหลัก โดยชุดข้อสมมติที่เพียงพอชุดหนึ่งคือ $\alpha_i$ เป็น iid ระหว่างบุคคล $\varepsilon_{it}$ เป็น iid ระหว่างบุคคลและช่วงเวลา และทั้ง 2 ส่วนเป็นอิสระจากกัน จึงต้องใช้เมทริกซ์ความแปรปรวนแบบ default มิใช่แบบ cluster-robust
#
# ในตัวอย่างจำกัด ผลต่างของเมทริกซ์ความแปรปรวนอาจไม่เป็น positive semi-definite เมื่อ $\hat V(\hat\beta_{FE})$ และ $\hat V(\hat\beta_{RE})$ ใช้ค่าประมาณความแปรปรวนของค่าคลาดเคลื่อนต่างกัน ตัวเลือก `sigmamore` ของ Stata แก้ปัญหานี้โดยใช้ค่าประมาณเดียวกันจาก RE กับทั้ง 2 เมทริกซ์
#
# การทดสอบแบบ robust ตามแนวทางของ Wooldridge (2002, อ้างถึงใน Cameron & Trivedi, 2009) ไม่ต้องอาศัยข้อสมมติ iid วิธีนี้เพิ่มตัวแปรที่เปลี่ยนแปลงตามเวลาซึ่งลบค่าเฉลี่ยของบุคคลแล้ว ($x_{1it}-\bar x_{1i}$) เข้าไปในสมการ RE โดยมี $\gamma$ เป็นค่าสัมประสิทธิ์ หากข้อสมมติของ RE เป็นจริง ความผันแปรภายในบุคคลและระหว่างบุคคลให้ค่าสัมประสิทธิ์เดียวกัน $\gamma$ จึงเท่ากับศูนย์ การทดสอบใช้ cluster-robust Wald test
#
# $$ y_{it}-\hat\theta\bar y_i = (1-\hat\theta)\alpha + (x_{it}-\hat\theta\bar x_i)'\beta + (x_{1it}-\bar x_{1i})'\gamma + v_{it} $$
#
# | Stata | Python |
# | --- | --- |
# | `hausman FE RE` | สูตร $H$ กับเมทริกซ์ความแปรปรวนแบบ default |
# | `hausman FE RE, sigmamore` | สูตร $H$ กับ $\hat\sigma^2$ เดียวกันจาก RE |
# | `test mdexp mdexp2 mdwks` | `ols_cluster(...).f_test(...)` |

# %%
diff = fe.params[xvary].to_numpy() - b_re[xvary].to_numpy()
q_fe = fe_iid.cov.loc[xvary, xvary].to_numpy() / sigma2_e        # เมทริกซ์ (X'X) ผกผันของ FE
v_re = re_iid.cov_params().loc[xvary, xvary].to_numpy()

for title, v_fe in (("Default version", sigma2_e * q_fe), ("Common error variance (sigmamore)", re_iid.scale * q_fe)):
    v_diff = v_fe - v_re
    h = diff @ np.linalg.solve(v_diff, diff)
    print(f"{title}: H = {h:.2f}, df = 3, p-value = {stats.chi2.sf(h, 3):.4f}")
    print("  signs of the eigenvalues of V_FE - V_RE:", np.sign(np.linalg.eigvalsh(v_diff)).astype(int))

hausman = pd.DataFrame({"FE": fe.params[xvary], "RE": b_re[xvary], "Difference": diff,
                        "S.E.": np.sqrt(np.diag(re_iid.scale * q_fe - v_re))})
print("\nCoefficients and standard errors of the difference (sigmamore)")
print(hausman.to_string(float_format=lambda v: f"{v:.7f}"))

auxiliary = pd.concat([quasi_X, (wage[xvary] - means[xvary]).add_prefix("md")], axis=1)
aux = ols_cluster(quasi_y, auxiliary, wage["id"])
wald = aux.f_test("mdexp = 0, mdexp2 = 0, mdwks = 0")
print(f"\nRobust test (auxiliary regression): F(3, {G - 1}) = {float(np.squeeze(wald.fvalue)):.2f}, "
      f"p-value = {float(np.squeeze(wald.pvalue)):.4f}")

# %% [markdown]
# การทดสอบ Hausman ที่ไม่ใช้ตัวเลือก `sigmamore` ให้ค่าสถิติ 6191.43 แต่เมทริกซ์ผลต่างของความแปรปรวนมีค่าเฉพาะ (eigenvalue) ติดลบ จึงไม่เป็น positive semi-definite ค่าสถิตินี้ไม่มีการแจกแจงไคสแควร์ตามทฤษฎีและไม่ควรใช้สรุปผล เมื่อใช้ค่าประมาณความแปรปรวนเดียวกันตามตัวเลือก `sigmamore` ค่าเฉพาะทุกค่าเป็นบวก และค่าสถิติเท่ากับ 1513.02 (p-value ต่ำกว่า 0.0001)
#
# การทดสอบแบบ robust ให้ค่า F เท่ากับ 597.47 (p-value ต่ำกว่า 0.0001) การทดสอบทั้ง 2 แบบปฏิเสธสมมติฐานหลักว่า $\alpha_i$ ไม่สัมพันธ์กับตัวแปรอธิบายที่ระดับนัยสำคัญ 0.01 ผลนี้สนับสนุนการใช้ FE สำหรับ `exp`, `exp2` และ `wks` ทั้งนี้ หัวข้อ 1.4 และ 1.10 ชี้ว่าค่าคลาดเคลื่อนไม่เป็น iid ข้อสมมติที่ค่าสถิติ $H$ แบบ `sigmamore` ต้องใช้จึงไม่น่าเป็นจริง ข้อสรุปควรอาศัยการทดสอบแบบ robust เป็นหลัก
#
# ตารางผลต่างแสดงว่าค่าของ `exp` จาก FE สูงกว่า RE เท่ากับ 0.0249 โดยมี standard error ของผลต่างเท่ากับ 0.0013 ขณะที่ผลต่างของ `wks` เท่ากับ -0.0001 และมี standard error เท่ากับ 0.0001 การปฏิเสธสมมติฐานหลักจึงมาจากตัวแปรประสบการณ์เป็นสำคัญ
#
# การตีความผลมีข้อควรระวัง 3 ข้อ ข้อแรก การปฏิเสธสมมติฐานหลักบอกเพียงว่า FE และ RE ให้ค่าต่างกันเกินกว่าที่ความคลาดเคลื่อนจากการสุ่มอธิบายได้ สาเหตุอาจรวมถึงการระบุแบบจำลองผิด เช่น การไม่ควบคุมผลของเวลา ข้อที่ 2 การไม่ปฏิเสธสมมติฐานหลักมิได้พิสูจน์ว่าข้อสมมติของ RE เป็นจริง และข้อที่ 3 การใช้ cluster-robust variance แทนในสูตร $H$ โดยตรงไม่ถูกต้อง เพราะ RE ไม่มีประสิทธิภาพเต็มที่เมื่อค่าคลาดเคลื่อนไม่เป็น iid

# %% [markdown]
# ## 1.12 การพยากรณ์หลัง OLS และ random effects
#
# ค่าพยากรณ์จากแบบจำลองพาเนลมี 2 แบบ แบบแรก (`xb`) ใช้ค่าเฉลี่ยของผลเฉพาะบุคคล ส่วนแบบที่ 2 (`xbu`) รวมค่าประมาณผลเฉพาะบุคคลของแต่ละคน
#
# $$ \hat y_{it}^{xb} = \hat\alpha + x_{it}'\hat\beta, \qquad \hat y_{it}^{xbu} = \hat\alpha + x_{it}'\hat\beta + \hat u_i, \qquad \hat u_i = \frac{T\hat\sigma_\alpha^2}{T\hat\sigma_\alpha^2+\hat\sigma_\varepsilon^2}\,\big(\bar y_i - \hat\alpha - \bar x_i'\hat\beta\big) $$
#
# ตัวคูณหน้าวงเล็บมีค่าน้อยกว่า 1 จึงปรับค่าเฉลี่ย residual ของแต่ละคนเข้าหาศูนย์ ขนาดของการปรับลดลงเมื่อ $T$ มากขึ้นหรือ $\sigma_\alpha^2$ สูงขึ้น ในข้อมูลชุดนี้ตัวคูณเท่ากับ 0.9686 ค่าเฉลี่ยของ residual จึงถูกปรับลงเพียงประมาณร้อยละ 3
#
# | Stata | Python |
# | --- | --- |
# | `predict xbols, xb` | `X @ pooled.params` |
# | `predict xbre, xb` | `X @ b_re` |
# | `predict xbure, xbu` | บวก `u_hat` เข้ากับ `xbre` |

# %%
pred = pd.DataFrame({"lwage": wage["lwage"]})
pred["xbols"] = X_wage.to_numpy() @ pooled.params.to_numpy()
pred["xbre"] = X_wage.to_numpy() @ b_re.to_numpy()
shrink = T * sigma2_u / (T * sigma2_u + sigma2_e)
u_hat = shrink * (pred["lwage"] - pred["xbre"]).groupby(wage["id"]).transform("mean")
pred["xbure"] = pred["xbre"] + u_hat

print(pred.agg(["mean", "std", "min", "max"]).T.round(4).to_string())
print("\nCorrelations")
print(pred.corr().round(4).to_string())
print(f"\nShrinkage factor = {shrink:.4f}")

# %% [markdown]
# สหสัมพันธ์ระหว่าง `lwage` กับค่าพยากรณ์ของ pooled OLS เท่ากับ 0.5325 และกับค่าพยากรณ์ `xb` ของ RE เท่ากับ 0.4278 ผลนี้เป็นไปตามคาด เพราะ OLS เลือกค่าสัมประสิทธิ์ที่ทำให้สหสัมพันธ์ดังกล่าวสูงที่สุด เมื่อรวมผลเฉพาะบุคคล สหสัมพันธ์เพิ่มเป็น 0.9375
#
# ค่าพยากรณ์ที่รวมผลเฉพาะบุคคลมีข้อจำกัด เนื่องจาก $\hat u_i$ ของแต่ละคนประมาณจากค่าสังเกตเพียง 7 ค่า จึงไม่คงเส้นคงวาในพาเนลสั้น นอกจากนี้ สหสัมพันธ์ที่สูงภายในตัวอย่างไม่ได้หมายความว่าแบบจำลองพยากรณ์บุคคลนอกตัวอย่างได้ดี เพราะผู้วิจัยไม่ทราบ $u_i$ ของบุคคลเหล่านั้น

# %% [markdown]
# # ส่วนที่ 2 แบบจำลองข้อมูลพาเนลไม่เชิงเส้น
#
# ## 2.1 ประเภทของแบบจำลองและข้อมูล RAND
#
# แบบจำลองไม่เชิงเส้นใช้กับตัวแปรตามที่มีค่าจำกัด เช่น ตัวแปรทวิภาคและจำนวนนับ ตัวประมาณค่าแบ่งเป็น 4 กลุ่มเช่นเดียวกับแบบจำลองเชิงเส้น แต่มีความแตกต่างสำคัญ 2 ข้อ
#
# ข้อแรก การประมาณ $\alpha_i$ ของทุกคนพร้อมกับ $\beta$ ในพาเนลสั้นโดยทั่วไปทำให้ $\hat\beta$ ไม่คงเส้นคงวา เนื่องจากจำนวน $\alpha_i$ เพิ่มขึ้นตามจำนวนบุคคล ขณะที่ $\alpha_i$ แต่ละตัวประมาณจากค่าสังเกตเพียงไม่กี่ปี ปัญหานี้เรียกว่า incidental parameters problem สำหรับ logit การกำหนดเงื่อนไขบนผลรวมของตัวแปรตามช่วยกำจัด $\alpha_i$ ได้ แต่วิธีนี้ใช้กับ probit ไม่ได้ ส่วน Poisson เป็นข้อยกเว้น เพราะการใส่ตัวแปรหุ่นของบุคคลทุกคนให้ค่าประมาณของ $\beta$ เท่ากับวิธีกำหนดเงื่อนไข จึงไม่เกิดปัญหาดังกล่าว
#
# ข้อที่ 2 แบบจำลอง random effects และ population-averaged โดยทั่วไปมีค่าคาดหมายแบบมีเงื่อนไขต่างกัน ค่าสัมประสิทธิ์จึงวัดปริมาณคนละอย่าง กล่าวคือ ค่าของ RE เป็นผลที่กำหนดให้ $\alpha_i$ คงที่ ส่วนค่าของ PA เป็นผลเฉลี่ยในประชากร แบบจำลอง logit เป็นตัวอย่างของกรณีนี้ อย่างไรก็ตาม หากผลเฉพาะบุคคลเป็นแบบบวกหรือแบบคูณ เช่น ในแบบจำลอง Poisson และมีค่าคาดหมายแบบมีเงื่อนไขที่ไม่ขึ้นกับตัวแปรอธิบาย ค่าสัมประสิทธิ์ความชันของทั้ง 2 แบบมีความหมายเดียวกัน
#
# | ตัวแปรตาม | pooled | population-averaged | random effects | fixed effects |
# | --- | --- | --- | --- | --- |
# | ทวิภาค | `logit` | `xtlogit, pa` | `xtlogit, re` | `xtlogit, fe` |
# | มีค่าเป็นศูนย์จำนวนมาก | `tobit` | ไม่มี | `xttobit` | ไม่มี |
# | จำนวนนับ | `poisson`, `nbreg` | `xtpoisson, pa`, `xtnbreg, pa` | `xtpoisson, re`, `xtnbreg, re` | `xtpoisson, fe`, `xtnbreg, fe` |
#
# RAND Health Insurance Experiment สุ่มแผนประกันให้แก่ครอบครัวเพื่อศึกษาว่าการใช้บริการทางการแพทย์เปลี่ยนแปลงตามอัตราร่วมจ่ายอย่างไร (Manning et al., 1987, อ้างถึงใน Cameron & Trivedi, 2009) เนื่องจากแผนประกันมาจากการสุ่ม จึงไม่คาดว่า `lcoins` สัมพันธ์กับลักษณะที่สังเกตไม่ได้ของบุคคล แบบจำลองที่ตรงกับคำถามของการทดลองจึงเป็น PA และ RE ส่วน FE นำเสนอเพื่อเปรียบเทียบวิธี
#
# การสุ่มทำในระดับครอบครัว สมาชิกในครอบครัวเดียวกันจึงได้รับแผนเดียวกันและอาจมีพฤติกรรมสัมพันธ์กัน standard error ที่จัดกลุ่มตามบุคคลรองรับสหสัมพันธ์ข้ามเวลาของบุคคลเดียวกัน แต่ไม่รองรับสหสัมพันธ์ระหว่างสมาชิกในครอบครัว จึงอาจต่ำกว่าค่าที่จัดกลุ่มตามครอบครัว ข้อมูลชุดนี้ไม่มีรหัสครอบครัว บทนี้จึงจัดกลุ่มตามบุคคลเช่นเดียวกับสไลด์บรรยาย

# %%
hie = pd.read_excel(data_path("Chap6_npanel.xlsx")).sort_values(["id", "year"]).reset_index(drop=True)
xlist = ["lcoins", "ndisease", "female", "age", "lfam", "child"]
outcomes = ["dmdu", "med", "mdu"]
print(hie[outcomes + xlist].agg(["count", "mean", "std", "min", "max"]).T.round(4).to_string())

obs_per_person = hie.groupby("id").size()
print(f"\nIndividuals = {len(obs_per_person)}, observations = {len(hie)}, average years per person = {obs_per_person.mean():.4f}")
patterns = pd.crosstab(hie["id"], hie["year"]).astype(str).replace("0", ".").agg("".join, axis=1).value_counts()
print("\nMost frequent participation patterns")
print(pd.DataFrame({"Freq.": patterns, "Percent": 100 * patterns / patterns.sum()}).head(5).round(2).to_string())

print("\nWithin and between variation")
print(xtsum(hie, xlist + outcomes).round(4).to_string(na_rep=""))
print("\ndmdu equals 1 exactly when mdu > 0:", bool((hie["dmdu"] == (hie["mdu"] > 0)).all()))
print("Observations with dmdu = 0 but med > 0:", int(((hie["dmdu"] == 0) & (hie["med"] > 0)).sum()))
print("\nObservations by plan type, coinsurance rate and lcoins")
print(hie.groupby(["idp", "coins", hie["lcoins"].round(4)]).size().to_string())

# %% [markdown]
# ข้อมูลเป็นพาเนลไม่สมดุล บุคคลร้อยละ 62.80 มีข้อมูลเฉพาะ 3 ปีแรก และร้อยละ 26.81 มีข้อมูลครบ 5 ปี สัดส่วนของค่าสังเกตที่มีการพบแพทย์เท่ากับ 0.6875 และจำนวนครั้งที่พบแพทย์เฉลี่ยเท่ากับ 2.86 ครั้งต่อปี นอกจากนี้ มีค่าสังเกต 1,857 ค่าที่ไม่ได้พบแพทย์แต่มีค่าใช้จ่ายทางการแพทย์มากกว่าศูนย์ `dmdu` จึงไม่ใช่ตัวแปรที่บอกว่ามีค่าใช้จ่ายหรือไม่
#
# ตัวแปร `lcoins`, `ndisease` และ `female` ไม่มีความผันแปรภายในบุคคล ส่วน `age`, `lfam` และ `child` มีความผันแปรภายในบุคคลน้อยเมื่อเทียบกับระหว่างบุคคล ตัวประมาณค่า FE ของ logit และ Poisson จึงประมาณค่าได้เฉพาะตัวแปร 3 ตัวหลัง และคาดว่าจะมีความแม่นยำต่ำ
#
# ตารางสุดท้ายแสดงว่า `lcoins` เท่ากับลอการิทึมของ `coins` บวก 1 ทุกค่าสังเกตเมื่อ `idp` เท่ากับ 0 แต่ไม่เป็นเช่นนั้นในแผนที่ `idp` เท่ากับ 1 กล่าวคือ มีค่าสังเกต 3,780 ค่าที่ `lcoins` เท่ากับ 4.5643 แม้ `coins` เท่ากับ 0 และมีค่าสังเกต 1,074 ค่าที่ `lcoins` เท่ากับ 0 แม้ `coins` เท่ากับ 100 ค่าสัมประสิทธิ์ของ `lcoins` จึงควรตีความตามค่าของตัวแปรนี้ มิใช่ตามอัตราร่วมจ่ายของแผนโดยตรง

# %% [markdown]
# ## 2.2 แบบจำลอง logit สำหรับการพบแพทย์
#
# ### ความคงอยู่ของการพบแพทย์
#
# ก่อนประมาณค่าแบบจำลอง ควรพิจารณาว่าการพบแพทย์ของบุคคลเดียวกันสัมพันธ์กันระหว่างปีมากเพียงใด ตารางความน่าจะเป็นของการเปลี่ยนสถานะ (Stata: `xttrans dmdu`) และสหสัมพันธ์กับค่าย้อนหลัง (Stata: `corr dmdu l.dmdu l2.dmdu`) ให้ข้อมูลดังกล่าว ค่าย้อนหลังต้องจับคู่ตามปีจริง เพราะบางคนมีข้อมูลไม่ต่อเนื่อง

# %%
def add_lags(data, v, n_lags):
    """เพิ่มค่าย้อนหลังโดยจับคู่ตามปีจริงของบุคคลเดียวกัน"""
    out = data[["id", "year", v]].copy()
    for k in range(1, n_lags + 1):
        previous = data[["id", "year", v]].rename(columns={v: f"L{k}.{v}"})
        previous["year"] = previous["year"] + k
        out = out.merge(previous, on=["id", "year"], how="left")
    return out.drop(columns=["id", "year"]).dropna()


print("Transition probabilities of dmdu (percent)")
print(xttrans(hie, "dmdu").round(2).to_string())
lags_dmdu = add_lags(hie, "dmdu", 2)
print(f"\nCorrelations (obs = {len(lags_dmdu)})")
print(lags_dmdu.corr().round(4).to_string())

# %% [markdown]
# ผู้ที่พบแพทย์ในปีหนึ่งมีสัดส่วนที่พบแพทย์อีกในการสังเกตครั้งถัดไปร้อยละ 80.27 ขณะที่ผู้ที่ไม่ได้พบแพทย์มีสัดส่วนดังกล่าวเพียงร้อยละ 41.13 สหสัมพันธ์กับค่าย้อนหลัง 1 ปีและ 2 ปีเท่ากับ 0.3861 และ 0.3601 ซึ่งใกล้เคียงกัน โครงสร้างสหสัมพันธ์แบบ exchangeable จึงเป็นการประมาณที่สมเหตุสมผลสำหรับตัวแปรนี้
#
# ตารางการเปลี่ยนสถานะใช้ค่าสังเกต 2 ครั้งที่อยู่ติดกันของบุคคลเดียวกันเช่นเดียวกับคำสั่ง `xttrans` ในจำนวนนี้มี 12 คู่จาก 14,278 คู่ที่ห่างกัน 2 ปี ซึ่งไม่มีผลต่อข้อสรุป

# %% [markdown]
# ### Pooled logit และ population-averaged logit
#
# แบบจำลอง logit กำหนดความน่าจะเป็นของการพบแพทย์เป็น
#
# $$ \Pr(y_{it}=1\mid x_{it}) = \Lambda(\alpha + x_{it}'\beta) = \frac{\exp(\alpha + x_{it}'\beta)}{1+\exp(\alpha + x_{it}'\beta)} $$
#
# โดย $\Lambda(\cdot)$ คือฟังก์ชันการแจกแจงสะสมแบบโลจิสติก pooled logit ประมาณค่าด้วย maximum likelihood โดยถือว่าค่าสังเกตเป็นอิสระต่อกัน ส่วน PA logit ใช้ GEE ที่ระบุ working correlation แบบ exchangeable ทั้ง 2 วิธีต้องอาศัยข้อสมมติว่าระบุความน่าจะเป็นแบบมีเงื่อนไขข้างต้นถูกต้อง และใช้ cluster-robust standard error เพื่อรองรับสหสัมพันธ์ภายในบุคคล
#
# | Stata | Python |
# | --- | --- |
# | `logit dmdu ..., vce(cluster id)` | `sm.Logit(y, X).fit(cov_type="cluster", ...)` |
# | `xtlogit dmdu ..., pa corr(exch) vce(robust)` | `gee_pa(..., sm.families.Binomial(), "exchangeable")` หรือ `sm.GEE(...)` |
#
# ค่าสัมประสิทธิ์ของ logit วัดผลต่อลอการิทึมของ odds เครื่องหมายจึงบอกทิศทาง แต่ขนาดไม่ใช่ผลต่อความน่าจะเป็น ผลส่วนเพิ่มเฉลี่ย (average marginal effect) แปลงผลให้อยู่ในหน่วยความน่าจะเป็น โดยใช้ผลต่างแบบไม่ต่อเนื่องสำหรับตัวแปรหุ่น
#
# สำหรับแบบจำลอง maximum likelihood แบบ pooled นั้น Stata ปรับ cluster-robust variance ด้วย $G/(G-1)$ ฟังก์ชัน `ml_cluster` ใช้ตัวปรับเดียวกัน เซลล์ต่อไปยังประมาณค่าด้วย `GEE` ของ statsmodels ซึ่งใช้สูตรประมาณสหสัมพันธ์ต่างจาก Stata เล็กน้อย และใช้ผลของ `gee_pa` เป็นค่าเริ่มต้นเพื่อลดเวลาคำนวณ

# %%
Z = sm.add_constant(hie[xlist]).astype(float)
G2 = hie["id"].nunique()


def ml_cluster(model, **options):
    """ประมาณค่าแบบ ML และคืนตารางที่ใช้ cluster-robust standard error ซึ่งปรับด้วย G/(G-1)"""
    res = model.fit(disp=0, cov_type="cluster",
                    cov_kwds={"groups": hie["id"].to_numpy(), "use_correction": False}, **options)
    return res, res.bse * np.sqrt(G2 / (G2 - 1))


logit_pool, se_logit_pool = ml_cluster(sm.Logit(hie["dmdu"], Z))
show(coef_table(logit_pool.params, se_logit_pool, Z.columns), "Pooled logit, cluster-robust standard errors")
joint_test(logit_pool.params, logit_pool.cov_params() * G2 / (G2 - 1), xlist)
print(f"log pseudolikelihood = {logit_pool.llf:.3f}, pseudo R2 = {logit_pool.prsquared:.4f}, "
      f"clusters = {G2}")

b_logit_pa, se_logit_pa, R_logit, v_logit_pa = gee_pa(hie["dmdu"], Z, hie["id"], hie["year"], sm.families.Binomial(), "exchangeable")
show(coef_table(b_logit_pa, se_logit_pa, Z.columns), "Population-averaged logit, exchangeable correlation, robust standard errors")
joint_test(b_logit_pa, v_logit_pa, xlist)
print(f"working correlation = {R_logit[0, 1]:.4f}")

gee_logit = sm.GEE(hie["dmdu"].to_numpy(float), Z, groups=hie["id"].to_numpy(), family=sm.families.Binomial(),
                   cov_struct=sm.cov_struct.Exchangeable()).fit(start_params=b_logit_pa.to_numpy())
print("\nstatsmodels GEE")
print(pd.DataFrame({"Coef.": gee_logit.params, "Std.Err.": gee_logit.bse}).round(4).to_string())

# %%
margins = logit_pool.get_margeff(at="overall", dummy=True)
print("Average marginal effects on Pr(dmdu = 1), pooled logit")
print(margins.summary_frame().iloc[:, :4].round(4).to_string())

# %% [markdown]
# ค่าสัมประสิทธิ์ของ `lcoins` เท่ากับ -0.1572 ใน pooled logit และ -0.1603 ใน PA logit ทั้ง 2 ค่าแตกต่างจากศูนย์อย่างมีนัยสำคัญทางสถิติที่ระดับ 0.01 ค่า `lcoins` ที่สูงขึ้นจึงสัมพันธ์กับความน่าจะเป็นของการพบแพทย์ที่ลดลง ผลส่วนเพิ่มเฉลี่ยเท่ากับ -0.0320 หมายความว่า เมื่อ `lcoins` เพิ่มขึ้น 0.1 ความน่าจะเป็นลดลงประมาณ 0.3 จุดร้อยละ การเพิ่มขึ้นของ `lcoins` ขนาดนี้เทียบเท่ากับอัตราร่วมจ่ายบวก 1 ที่เพิ่มขึ้นประมาณร้อยละ 10 เฉพาะในแผนที่ `idp` เท่ากับ 0
#
# ผู้หญิงมีความน่าจะเป็นที่จะพบแพทย์สูงกว่าผู้ชาย 6.3 จุดร้อยละโดยเฉลี่ยเมื่อปัจจัยอื่นเท่ากัน และดัชนีโรคเรื้อรังที่สูงขึ้น 1 หน่วยสัมพันธ์กับความน่าจะเป็นที่สูงขึ้นประมาณ 1.0 จุดร้อยละ ส่วนค่าสัมประสิทธิ์ของ `child` ไม่แตกต่างจากศูนย์อย่างมีนัยสำคัญทางสถิติที่ระดับ 0.05 ทั้ง 2 วิธี
#
# ค่าสัมประสิทธิ์ของ `lfam` เป็นลบและแตกต่างจากศูนย์อย่างมีนัยสำคัญทางสถิติที่ระดับ 0.01 โดยขนาดครอบครัวที่ใหญ่ขึ้นร้อยละ 10 สัมพันธ์กับความน่าจะเป็นที่ลดลงประมาณ 0.4 จุดร้อยละ สำหรับ `age` ผลขึ้นกับวิธีที่ใช้ กล่าวคือ p-value เท่ากับ 0.056 ใน pooled logit และ 0.030 ใน PA logit จึงควรสรุปด้วยความระมัดระวัง
#
# ค่า pseudo R-squared เท่ากับ 0.0450 วัดการเพิ่มขึ้นของ log likelihood เมื่อเทียบกับแบบจำลองที่มีเพียงค่าคงที่ และไม่ตีความเป็นสัดส่วนความผันแปรที่อธิบายได้ ส่วน working correlation ของ PA logit เท่ากับ 0.3403 แสดงว่าการพบแพทย์ของบุคคลเดียวกันในปีต่างกันยังสัมพันธ์กันแม้ควบคุมตัวแปรอธิบายแล้ว
#
# pooled logit และ PA logit ให้ค่าใกล้กัน เพราะทั้ง 2 วิธีประมาณค่าคาดหมายแบบมีเงื่อนไขเดียวกัน เนื่องจากแผนประกันมาจากการสุ่ม ค่าประมาณของ `lcoins` จึงสะท้อนความแตกต่างเชิงสาเหตุระหว่างกลุ่มแผนประกันที่มีค่า `lcoins` ต่างกัน หากการสุ่มสมบูรณ์และการออกจากการทดลองไม่สัมพันธ์กับแผนประกัน อย่างไรก็ตาม ค่าประมาณนี้ไม่สามารถแยกผลของอัตราร่วมจ่ายออกจากองค์ประกอบอื่นของแผนประกันได้ ส่วนค่าสัมประสิทธิ์ของตัวแปรอื่นเป็นความสัมพันธ์เชิงสถิติ

# %% [markdown]
# ### Fixed-effects (conditional) logit
#
# FE logit ยอมให้ $\alpha_i$ สัมพันธ์กับตัวแปรอธิบาย โดยกำจัด $\alpha_i$ ด้วยการกำหนดเงื่อนไขบนผลรวม $s_i = \sum_t y_{it}$ ความน่าจะเป็นแบบมีเงื่อนไขของลำดับที่สังเกตได้คือ
#
# $$ \Pr\Big(y_{i1},\dots,y_{iT_i}\,\Big|\, \sum_t y_{it} = s_i\Big) = \frac{\exp\big(\sum_t y_{it}x_{it}'\beta\big)}{\sum_{d\in B_i}\exp\big(\sum_t d_t x_{it}'\beta\big)} $$
#
# โดย $B_i$ คือเซตของลำดับ 0 และ 1 ทุกแบบที่มีผลรวมเท่ากับ $s_i$ ค่า $\alpha_i$ ตัดกันระหว่างเศษและส่วน จึงไม่ปรากฏในสมการ
#
# วิธีนี้มีผลตามมา 2 ข้อ ข้อแรก ตัวแปรที่คงที่ตามเวลา ได้แก่ `lcoins`, `ndisease` และ `female` ตัดกันในลักษณะเดียวกับ $\alpha_i$ จึงประมาณค่าสัมประสิทธิ์ไม่ได้ ข้อที่ 2 บุคคลที่พบแพทย์ทุกปีหรือไม่พบเลยมีลำดับที่เป็นไปได้เพียงแบบเดียว จึงไม่ให้ข้อมูลเกี่ยวกับ $\beta$ และไม่อยู่ในการประมาณค่า วิธีนี้ยังต้องอาศัยข้อสมมติว่าค่าสังเกตของบุคคลเดียวกันเป็นอิสระต่อกันเมื่อกำหนด $\alpha_i$ และตัวแปรอธิบาย
#
# | Stata | Python |
# | --- | --- |
# | `xtlogit dmdu ..., fe` | `fe_logit(y, X, id)` |
#
# ฟังก์ชัน `fe_logit` ต่อไปนี้คำนวณ likelihood ตามสมการข้างต้น โดยจัดบุคคลที่มีจำนวนปีและผลรวมเท่ากันไว้ในกลุ่มเดียวกันเพื่อลดเวลาคำนวณ แล้วหาค่าสูงสุดด้วยวิธี Newton-Raphson

# %%
def fe_logit(y, X, entity, tol=1e-10):
    """Conditional logit: คืนค่าสัมประสิทธิ์ standard error ค่า log likelihood ที่จุดประมาณและที่ศูนย์ และจำนวนกลุ่ม"""
    y, x, g = np.asarray(y, float), X.to_numpy(float), np.asarray(entity)
    order = np.argsort(g, kind="stable")
    y, x, g = y[order], x[order], g[order]
    _, start, size = np.unique(g, return_index=True, return_counts=True)
    total = np.add.reduceat(y, start)
    blocks = []
    for n_t in np.unique(size):
        for s in range(1, n_t):
            first = start[(size == n_t) & (total == s)]
            if len(first) == 0:
                continue
            rows = first[:, None] + np.arange(n_t)
            sequences = np.array([[t in c for t in range(n_t)] for c in combinations(range(n_t), s)], float)
            blocks.append((np.einsum("gt,gtk->gk", y[rows], x[rows]), np.einsum("ct,gtk->gck", sequences, x[rows])))

    def evaluate(b):
        loglik, grad, info = 0.0, np.zeros(x.shape[1]), np.zeros((x.shape[1], x.shape[1]))
        for observed, possible in blocks:
            eta = possible @ b
            top = eta.max(axis=1, keepdims=True)
            weight = np.exp(eta - top)
            denom = weight.sum(axis=1, keepdims=True)
            p = weight / denom
            mean = np.einsum("gc,gck->gk", p, possible)
            loglik += (observed @ b).sum() - (np.log(denom) + top).sum()
            grad += (observed - mean).sum(axis=0)
            info += np.einsum("gc,gci,gcj->ij", p, possible, possible) - mean.T @ mean
        return loglik, grad, info

    b = np.zeros(x.shape[1])
    loglik0 = evaluate(b)[0]
    for _ in range(100):
        loglik, grad, info = evaluate(b)
        step = np.linalg.solve(info, grad)
        b = b + step
        if np.abs(step).max() < tol:
            break
    se = np.sqrt(np.diag(np.linalg.inv(info)))
    return pd.Series(b, X.columns), pd.Series(se, X.columns), loglik, loglik0, sum(len(o) for o, _ in blocks)


xfe = ["age", "lfam", "child"]
share = hie.groupby("id")["dmdu"].transform("mean")
movers = hie[(share > 0) & (share < 1)]
print(f"All individuals: {G2}, individuals whose dmdu changes: {movers['id'].nunique()}, observations used: {len(movers)}")

b_logit_fe, se_logit_fe, ll, ll0, n_groups = fe_logit(movers["dmdu"], movers[xfe], movers["id"])
show(coef_table(b_logit_fe, se_logit_fe, xfe), "Fixed-effects (conditional) logit, default standard errors")
print(f"log likelihood = {ll:.4f}, LR chi2(3) = {2 * (ll - ll0):.2f}, p-value = {stats.chi2.sf(2 * (ll - ll0), 3):.4f}, "
      f"groups = {n_groups}")

# %% [markdown]
# การประมาณค่าใช้บุคคลเพียง 2,449 คนจาก 5,908 คน และ 9,025 ค่าสังเกตจาก 20,186 ค่า เพราะคนที่เหลือไม่มีการเปลี่ยนแปลงของ `dmdu` ค่าสัมประสิทธิ์ของ `age` เท่ากับ -0.0342 ซึ่งมีเครื่องหมายตรงข้ามกับ pooled logit (0.0043) และค่าของ `lfam` เท่ากับ 0.4788 ซึ่งมีเครื่องหมายตรงข้ามกับ pooled logit (-0.2048) เช่นกัน
#
# ค่า $\exp(\hat\beta)$ คืออัตราส่วน odds (odds ratio) สำหรับ `age` ค่านี้เท่ากับ 0.966 หมายความว่า เมื่อบุคคลเดิมมีอายุเพิ่มขึ้น 1 ปี odds ของการพบแพทย์ลดลงประมาณร้อยละ 3.4
#
# standard error ของ FE สูงกว่ามาก เช่น ของ `age` เท่ากับ 0.0184 เทียบกับ 0.0022 ของ pooled logit ค่าสัมประสิทธิ์ทั้ง 3 ค่าไม่แตกต่างจากศูนย์อย่างมีนัยสำคัญทางสถิติที่ระดับ 0.05 เมื่อทดสอบรายตัว แม้การทดสอบร่วมจะปฏิเสธสมมติฐานว่าทุกตัวเท่ากับศูนย์ที่ระดับ 0.05 (LR เท่ากับ 10.74 และ p-value 0.0132) สาเหตุที่ผลไม่แม่นยำคือ ตัวแปรเหล่านี้มีความผันแปรภายในบุคคลน้อย
#
# อายุของทุกคนเพิ่มขึ้นตามเวลา ค่าสัมประสิทธิ์ของ `age` ใน FE จึงรวมการเปลี่ยนแปลงตามปีของการทดลองไว้ด้วย นอกจากนี้ FE logit ไม่ให้ค่าประมาณของ $\alpha_i$ จึงคำนวณผลส่วนเพิ่มต่อความน่าจะเป็นไม่ได้หากไม่กำหนดค่าของ $\alpha_i$

# %% [markdown]
# ### Random-effects logit และการเปรียบเทียบตัวประมาณค่า
#
# RE logit ถือว่า $\alpha_i$ เป็นตัวแปรสุ่มที่มีการแจกแจงปกติ มีค่าเฉลี่ย $\alpha$ และความแปรปรวน $\sigma_\alpha^2$ แล้วหา likelihood ของแต่ละบุคคลโดยอินทิเกรตเหนือการแจกแจงดังกล่าว
#
# $$ L_i(\beta,\sigma_\alpha) = \int \prod_t \Lambda(\alpha_i + x_{it}'\beta)^{y_{it}}\,[1-\Lambda(\alpha_i + x_{it}'\beta)]^{1-y_{it}}\,\phi(\alpha_i;\alpha,\sigma_\alpha^2)\,d\alpha_i $$
#
# ความคงเส้นคงวาต้องอาศัยข้อสมมติ 3 ข้อ ข้อแรก $\alpha_i$ เป็นอิสระจากตัวแปรอธิบาย ข้อที่ 2 $\alpha_i$ มีการแจกแจงปกติ และข้อที่ 3 ค่าสังเกตของบุคคลเดียวกันเป็นอิสระต่อกันเมื่อกำหนด $\alpha_i$ และตัวแปรอธิบาย ข้อสมมติข้อแรกเป็นความแตกต่างหลักจาก FE logit
#
# อินทิกรัลนี้ไม่มีรูปแบบปิด จึงใช้วิธี adaptive Gauss-Hermite quadrature ซึ่งแทนอินทิกรัลด้วยผลรวมถ่วงน้ำหนักที่จุดคำนวณ 12 จุด โดยเลื่อนจุดคำนวณให้อยู่รอบค่าเฉลี่ยของ $\alpha_i$ เมื่อกำหนดข้อมูลของบุคคลนั้น Stata ใช้วิธีและจำนวนจุดเดียวกัน
#
# | Stata | Python |
# | --- | --- |
# | `xtlogit dmdu ..., re` | `re_normal(y, X, id, logit_density, start)` |
# | `estimates table POOLED PA RE FE` | ฟังก์ชัน `side_by_side` |
#
# ฟังก์ชัน `re_normal` ใช้กับแบบจำลองอื่นที่ผลเฉพาะบุคคลมีการแจกแจงปกติได้ โดยเปลี่ยนฟังก์ชันความหนาแน่นของตัวแปรตาม หัวข้อ 2.3 และ 2.4 จึงใช้ฟังก์ชันนี้กับ Tobit และ Poisson ส่วนฟังก์ชัน `newton_ml` หาค่าสูงสุดของ log likelihood และคืนเมทริกซ์ความแปรปรวนทั้งแบบ default และแบบ cluster-robust
#
# ตารางผลแสดงส่วนเบี่ยงเบนมาตรฐานของ $\alpha_i$ (`sigma_u`) และสัดส่วนความแปรปรวน (`rho`) ด้วย ค่าสถิติ LR ทดสอบสมมติฐานว่า $\sigma_\alpha$ เท่ากับศูนย์

# %%
def newton_ml(evaluate, start, names, tol=1e-8):
    """หาค่าสูงสุดของ log likelihood ด้วยวิธี Newton-Raphson โดย evaluate(q) คืน log likelihood และ score รายบุคคล"""
    q = np.asarray(start, float)
    for _ in range(100):
        loglik, score = evaluate(q, update=True)
        gradient = score.sum(axis=0)
        # อนุพันธ์อันดับ 2 คำนวณจากผลต่างของ score
        h = 1e-6 * np.maximum(np.abs(q), 1.0)
        hessian = np.column_stack([(evaluate(q + h * unit)[1].sum(axis=0) - gradient) / h[j]
                                   for j, unit in enumerate(np.eye(len(q)))])
        hessian = (hessian + hessian.T) / 2
        step = -np.linalg.solve(hessian, gradient)
        if np.abs(step / np.maximum(np.abs(q), 1.0)).max() < tol:
            break
        while evaluate(q + step)[0].sum() < loglik.sum() - 1e-6 and np.abs(step).max() > tol:
            step = step / 2
        q = q + step
    v = np.linalg.inv(-hessian)
    v_cluster = v @ (score.T @ score) @ v * len(score) / (len(score) - 1)
    return pd.Series(q, names), pd.DataFrame(v, names, names), pd.DataFrame(v_cluster, names, names), loglik.sum()


def re_normal(y, X, entity, density, start, extra=(), n_nodes=12):
    """แบบจำลอง random effects ที่ผลเฉพาะบุคคลมีการแจกแจงปกติ ประมาณค่าด้วย adaptive Gauss-Hermite quadrature"""
    y, x, k = np.asarray(y, float)[:, None], X.to_numpy(float), X.shape[1]
    # ข้อมูลต้องเรียงตามบุคคล first คือแถวแรกของแต่ละคน และ g คือลำดับของบุคคลในแต่ละแถว
    _, first, g = np.unique(np.asarray(entity), return_index=True, return_inverse=True)
    node, weight = np.polynomial.hermite.hermgauss(n_nodes)
    center, spread = np.zeros(len(first)), np.full(len(first), np.exp(start[k]))

    def total(values):
        return np.add.reduceat(values, first, axis=0)

    def integrate(q):
        sigma = np.exp(q[k])
        a = center[:, None] + np.sqrt(2) * spread[:, None] * node
        logf, d_eta, d_extra = density(y, (x @ q[:k])[:, None] + a[g], q[k + 1:])
        parts = (total(logf) + np.log(weight) + node ** 2 + np.log(spread / sigma)[:, None]
                 - 0.5 * (a / sigma) ** 2 - 0.5 * np.log(np.pi))
        loglik = logsumexp(parts, axis=1)
        return loglik, np.exp(parts - loglik[:, None]), a, d_eta, d_extra

    def evaluate(q, update=False):
        nonlocal center, spread
        for _ in range(50 if update else 0):
            # ย้ายจุดคำนวณไปที่ค่าเฉลี่ยและส่วนเบี่ยงเบนมาตรฐานของผลเฉพาะบุคคลเมื่อกำหนดข้อมูลของบุคคลนั้น
            _, p, a, _, _ = integrate(q)
            previous, center = center, (p * a).sum(axis=1)
            spread = np.sqrt((p * (a - center[:, None]) ** 2).sum(axis=1))
            if np.abs(center - previous).max() < 1e-6 * np.exp(q[k]):
                break
        loglik, p, a, d_eta, d_extra = integrate(q)
        score = [total((p[g] * d_eta).sum(axis=1)[:, None] * x),
                 (p * ((a / np.exp(q[k])) ** 2 - 1)).sum(axis=1)[:, None]]
        if d_extra is not None:
            score.append((p * total(d_extra)).sum(axis=1)[:, None])
        return loglik, np.hstack(score)

    return newton_ml(evaluate, start, list(X.columns) + ["ln_sigma_u"] + list(extra))


def logit_density(y, eta, _):
    return -np.logaddexp(0, (1 - 2 * y) * eta), y - expit(eta), None


def std_err(v):
    return pd.Series(np.sqrt(np.diag(v)), v.index)


b_logit_re, v_logit_re, _, ll_logit_re = re_normal(hie["dmdu"], Z, hie["id"], logit_density, np.append(logit_pool.params, 0.0))
se_logit_re = std_err(v_logit_re)
show(coef_table(b_logit_re[Z.columns], se_logit_re[Z.columns], Z.columns), "Random-effects logit, default standard errors")
s_u, se_ln = np.exp(b_logit_re["ln_sigma_u"]), se_logit_re["ln_sigma_u"]
rho_logit = s_u ** 2 / (s_u ** 2 + np.pi ** 2 / 3)
print(f"sigma_u = {s_u:.4f} ({s_u * se_ln:.4f}), rho = {rho_logit:.4f} ({2 * rho_logit * (1 - rho_logit) * se_ln:.4f})")
print(f"log likelihood = {ll_logit_re:.3f}, LR test of sigma_u = 0: chibar2(01) = {2 * (ll_logit_re - logit_pool.llf):.2f}")
joint_test(b_logit_re, v_logit_re, xlist)

# %%
def side_by_side(results, variables):
    rows = {}
    for v in variables:
        rows[(v, "b")] = {c: b.get(v, np.nan) for c, (b, s) in results.items()}
        rows[(v, "se")] = {c: s.get(v, np.nan) for c, (b, s) in results.items()}
    return pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.4f}", na_rep="")


print("Panel logit estimators")
print(side_by_side({"POOLED": (logit_pool.params, se_logit_pool), "PA": (b_logit_pa, se_logit_pa),
                    "RE": (b_logit_re, se_logit_re), "FE": (b_logit_fe, se_logit_fe)}, xlist + ["const"]))

# %% [markdown]
# RE logit ให้ค่าสัมประสิทธิ์ของ `lcoins` เท่ากับ -0.2404 ซึ่งมีขนาดประมาณ 1.5 เท่าของ PA (-0.1603) ความแตกต่างนี้มิได้แสดงว่าวิธีใดวิธีหนึ่งผิด เพราะ RE วัดผลต่อบุคคลที่มี $\alpha_i$ ค่าหนึ่ง ส่วน PA วัดผลเฉลี่ยในประชากร เมื่อ $\sigma_\alpha$ มากกว่าศูนย์ ค่าสัมประสิทธิ์ของ PA จะมีขนาดเล็กกว่า การเปรียบเทียบขนาดของผลระหว่าง 2 วิธีจึงควรใช้ผลส่วนเพิ่มต่อความน่าจะเป็นที่เฉลี่ยในประชากร มิใช่ค่าสัมประสิทธิ์โดยตรง
#
# สำหรับ logit ที่ $\alpha_i$ มีการแจกแจงปกติ ค่าของ PA มีขนาดประมาณค่าของ RE หารด้วย $\sqrt{1+0.346\,\sigma_\alpha^2}$ ซึ่งในที่นี้เท่ากับ 1.48 ค่า -0.2404 จึงเทียบได้กับประมาณ -0.163 ใกล้เคียงกับค่าของ PA ส่วนค่า z ของ `lcoins` เท่ากับ -14.76 ใน RE และ -14.87 ใน PA แสดงว่าหลักฐานที่คัดค้านสมมติฐานว่าสัมประสิทธิ์เท่ากับศูนย์มีน้ำหนักใกล้เคียงกัน แต่ค่า z ไม่ได้วัดขนาดของผล
#
# ค่า `rho` คำนวณจาก $\sigma_\alpha^2/(\sigma_\alpha^2+\pi^2/3)$ โดย $\pi^2/3$ คือความแปรปรวนของค่าคลาดเคลื่อนที่มีการแจกแจงโลจิสติก ค่า 0.5087 หมายความว่า ประมาณครึ่งหนึ่งของความแปรปรวนของค่าคลาดเคลื่อนรวมในสมการตัวแปรแฝงมาจากความแตกต่างระหว่างบุคคลที่สังเกตไม่ได้ ซึ่งสอดคล้องกับความคงอยู่ของการพบแพทย์ในตารางความน่าจะเป็นของการเปลี่ยนสถานะ

# %% [markdown]
# ## 2.3 แบบจำลอง Tobit สำหรับค่าใช้จ่ายทางการแพทย์
#
# ค่าใช้จ่ายทางการแพทย์ `med` มีค่าเป็นศูนย์จำนวนมาก แบบจำลอง random-effects Tobit กำหนดตัวแปรแฝง
#
# $$ y_{it}^* = x_{it}'\beta + \alpha_i + \varepsilon_{it}, \qquad y_{it} = \max(0,\, y_{it}^*) $$
#
# โดย $\alpha_i$ และ $\varepsilon_{it}$ มีการแจกแจงปกติ มีความแปรปรวนคงที่ และไม่สัมพันธ์กับตัวแปรอธิบาย ข้อสมมติเรื่องการแจกแจงมีความสำคัญมาก เพราะตัวประมาณค่า Tobit ไม่คงเส้นคงวาหากค่าคลาดเคลื่อนไม่ได้มีการแจกแจงปกติหรือมีความแปรปรวนไม่คงที่ ทั้งนี้ ไม่มีตัวประมาณค่า fixed effects ที่กำจัด $\alpha_i$ ด้วยวิธีการกำหนดเงื่อนไขสำหรับ Tobit
#
# | Stata | Python |
# | --- | --- |
# | `xtsum med` | `xtsum(hie, ["med"])` |
# | `xttobit med lcoins ndisease female age lfam child, ll(0) nolog` | `re_normal(y, X, id, tobit_density, start, ["ln_sigma_e"])` |

# %%
n_zero = int((hie["med"] == 0).sum())
print(xtsum(hie, ["med"]).round(3).to_string(na_rep=""))
print(f"\nObservations with med = 0: {n_zero} of {len(hie)} ({100 * n_zero / len(hie):.1f}%)")
print(f"Median = {hie['med'].median():.2f}, mean = {hie['med'].mean():.2f}, 99th percentile = {hie['med'].quantile(0.99):.2f}")


def tobit_density(y, eta, extra):
    """Tobit ที่มีค่าต่ำสุดเท่ากับศูนย์: extra คือลอการิทึมของ sigma_e"""
    s = np.exp(extra[0])
    r = (y - eta) / s
    logf, d_eta, d_extra = -0.5 * r ** 2 - np.log(s) - 0.5 * np.log(2 * np.pi), r / s, r ** 2 - 1
    zero = y[:, 0] == 0
    r0 = r[zero]
    logf[zero] = log_ndtr(r0)
    ratio = np.exp(-0.5 * r0 ** 2 - 0.5 * np.log(2 * np.pi) - logf[zero])
    d_eta[zero], d_extra[zero] = -ratio / s, -r0 * ratio
    return logf, d_eta, d_extra


ols_med = sm.OLS(hie["med"], Z).fit()
ln_s = 0.5 * np.log(ols_med.scale / 2)
b_tobit, v_tobit, _, ll_tobit = re_normal(hie["med"], Z, hie["id"], tobit_density,
                                          np.append(ols_med.params, [ln_s, ln_s]), ["ln_sigma_e"])
se_tobit = std_err(v_tobit)
show(coef_table(b_tobit[Z.columns], se_tobit[Z.columns], Z.columns), "Random-effects Tobit, default standard errors", digits=4)
s_u, s_e = np.exp(b_tobit["ln_sigma_u"]), np.exp(b_tobit["ln_sigma_e"])
print(f"sigma_u = {s_u:.2f} ({s_u * se_tobit['ln_sigma_u']:.2f}), sigma_e = {s_e:.2f} ({s_e * se_tobit['ln_sigma_e']:.2f}), "
      f"rho = {s_u ** 2 / (s_u ** 2 + s_e ** 2):.4f}, log likelihood = {ll_tobit:.2f}")
joint_test(b_tobit, v_tobit, xlist)

# %% [markdown]
# ค่าสังเกต 4,453 ค่าจาก 20,186 ค่า หรือร้อยละ 22.1 มีค่าใช้จ่ายเป็นศูนย์ ค่าสัมประสิทธิ์ของตัวแปรอธิบายทุกตัวแตกต่างจากศูนย์อย่างมีนัยสำคัญทางสถิติที่ระดับ 0.05 ค่า `sigma_u` และ `sigma_e` คือส่วนเบี่ยงเบนมาตรฐานของ $\alpha_i$ และ $\varepsilon_{it}$ ส่วน `rho` เท่ากับ 0.2123 หมายความว่า ประมาณร้อยละ 21 ของความแปรปรวนของค่าคลาดเคลื่อนรวมมาจากผลเฉพาะบุคคล
#
# ค่าสัมประสิทธิ์วัดผลต่อตัวแปรแฝง $y^*$ มิใช่ผลต่อค่าใช้จ่ายที่สังเกตได้ เช่น ค่าของ `lcoins` หมายความว่า เมื่อ `lcoins` เพิ่มขึ้น 0.1 ค่าของตัวแปรแฝงลดลงประมาณ 3 หน่วย ซึ่งเทียบเท่ากับผลของอัตราร่วมจ่ายบวก 1 ที่เพิ่มขึ้นประมาณร้อยละ 10 เฉพาะในแผนที่ `idp` เท่ากับ 0 ผลต่อค่าคาดหมายของค่าใช้จ่ายที่สังเกตได้มีขนาดเล็กกว่าค่าสัมประสิทธิ์ เพราะเท่ากับค่าสัมประสิทธิ์คูณด้วยความน่าจะเป็นที่ค่าใช้จ่ายมากกว่าศูนย์
#
# ค่ามัธยฐานของ `med` เท่ากับ 35.36 ขณะที่ค่าเฉลี่ยเท่ากับ 171.59 การแจกแจงจึงเบ้ขวามาก ข้อสมมติเรื่องการแจกแจงปกติของค่าคลาดเคลื่อนในหน่วยระดับจึงมีความเป็นไปได้น้อย และควรตีความผลของ Tobit ด้วยความระมัดระวัง

# %% [markdown]
# ## 2.4 แบบจำลอง Poisson สำหรับจำนวนครั้งที่พบแพทย์
#
# ### ลักษณะของข้อมูล
#
# จำนวนครั้งที่พบแพทย์ `mdu` เป็นจำนวนนับ แบบจำลอง Poisson กำหนดให้ความแปรปรวนแบบมีเงื่อนไขเท่ากับค่าเฉลี่ยแบบมีเงื่อนไข เซลล์ต่อไปจึงแสดงการแจกแจง ความคงอยู่ระหว่างปี และค่าเฉลี่ยกับความแปรปรวน โดยรวมค่าที่ตั้งแต่ 4 ครั้งขึ้นไปเป็นกลุ่มเดียวในตารางการเปลี่ยนสถานะตามสไลด์บรรยาย

# %%
hie["mdushort"] = hie["mdu"].clip(upper=4)
print("Transition probabilities of mdu, 4 = four or more (percent)")
print(xttrans(hie, "mdushort").round(2).to_string())
lags_mdu = add_lags(hie, "mdu", 1)
print(f"\nCorrelation of mdu and its first lag (obs = {len(lags_mdu)}): {lags_mdu.corr().iloc[0, 1]:.4f}")
print(f"Mean = {hie['mdu'].mean():.4f}, variance = {hie['mdu'].var():.4f}, "
      f"ratio = {hie['mdu'].var() / hie['mdu'].mean():.3f}, share of zeros = {(hie['mdu'] == 0).mean():.4f}")

fig, ax = plt.subplots(figsize=(7, 4))
visits = hie["mdu"].clip(upper=20).astype(int).value_counts(normalize=True).sort_index()
ax.bar(visits.index, visits.to_numpy(), color="steelblue")
ax.set(title="Distribution of annual doctor visits (20 = 20 or more)", xlabel="Number of visits", ylabel="Share of observations")
plt.tight_layout()
plt.show()

# %% [markdown]
# ความแปรปรวนเท่ากับ 20.29 ซึ่งสูงกว่าค่าเฉลี่ย 2.86 ประมาณ 7 เท่า ค่านี้เป็นค่าก่อนควบคุมตัวแปรอธิบาย จึงเป็นเพียงข้อบ่งชี้เบื้องต้นของภาวะที่ความแปรปรวนสูงกว่าค่าเฉลี่ย (overdispersion) ส่วนการทดสอบแบบมีเงื่อนไขอยู่ในหัวข้อ 2.5 ผู้ที่พบแพทย์ตั้งแต่ 4 ครั้งขึ้นไปในปีหนึ่งยังคงอยู่ในกลุ่มเดิมในการสังเกตครั้งถัดไปร้อยละ 55.23 และสหสัมพันธ์กับค่าปีก่อนเท่ากับ 0.6184 การอนุมานจึงต้องรองรับทั้งความแปรปรวนที่สูงและสหสัมพันธ์ภายในบุคคล
#
# กราฟแสดงว่าการแจกแจงเบ้ขวา โดยค่าสังเกตร้อยละ 31.25 ไม่มีการพบแพทย์เลย และมีเพียงส่วนน้อยที่พบแพทย์ตั้งแต่ 20 ครั้งขึ้นไป

# %% [markdown]
# ### Pooled Poisson และ population-averaged Poisson
#
# แบบจำลองกำหนดค่าคาดหมายแบบมีเงื่อนไขเป็นรูปเอกซ์โพเนนเชียล
#
# $$ E[y_{it}\mid x_{it}] = \exp(\alpha + x_{it}'\beta) $$
#
# ตัวประมาณค่า Poisson คงเส้นคงวาเมื่อระบุค่าคาดหมายนี้ถูกต้อง แม้ข้อมูลไม่ได้มีการแจกแจง Poisson อย่างไรก็ตาม default standard error ต้องอาศัยข้อสมมติว่าความแปรปรวนเท่ากับค่าเฉลี่ย จึงควรใช้ cluster-robust standard error ส่วน PA Poisson ใช้ GEE ที่ระบุ working correlation เพื่อเพิ่มประสิทธิภาพ สไลด์บรรยายใช้แบบ unstructured และใช้แบบ exchangeable ในตารางเปรียบเทียบ
#
# | Stata | Python |
# | --- | --- |
# | `poisson mdu ..., vce(cluster id)` | `sm.Poisson(y, X).fit(cov_type="cluster", ...)` |
# | `xtpoisson mdu ..., pa corr(unstr) vce(robust)` | `gee_pa(..., sm.families.Poisson(), "unstructured")` |
# | `xtpoisson mdu ..., pa corr(exch) vce(robust)` | `gee_pa(..., "exchangeable")` หรือ `sm.GEE(...)` |
#
# ค่าสัมประสิทธิ์เป็น semi-elasticity กล่าวคือ เมื่อตัวแปรเพิ่มขึ้น 1 หน่วย จำนวนครั้งที่คาดหมายเปลี่ยนแปลงเป็นสัดส่วน $\exp(\beta)-1$ หากตัวแปรอยู่ในรูปลอการิทึม ค่าสัมประสิทธิ์คือความยืดหยุ่น

# %%
pois_pool, se_pois_pool = ml_cluster(sm.Poisson(hie["mdu"], Z))
show(coef_table(pois_pool.params, se_pois_pool, Z.columns), "Pooled Poisson, cluster-robust standard errors")
joint_test(pois_pool.params, pois_pool.cov_params() * G2 / (G2 - 1), xlist)
print(f"log pseudolikelihood = {pois_pool.llf:.3f}, pseudo R2 = {pois_pool.prsquared:.4f}")
pois_default = sm.Poisson(hie["mdu"], Z).fit(disp=0)
print("Ratio of cluster-robust to default standard errors:", (se_pois_pool / pois_default.bse).round(2).to_dict())

poisson_family = sm.families.Poisson()
b_pois_un, se_pois_un, R_pois, v_pois_un = gee_pa(hie["mdu"], Z, hie["id"], hie["year"], poisson_family, "unstructured")
show(coef_table(b_pois_un, se_pois_un, Z.columns), "Population-averaged Poisson, unstructured correlation, robust standard errors")
joint_test(b_pois_un, v_pois_un, xlist)
print("\nEstimated working correlation")
print(pd.DataFrame(R_pois, index=range(1, 6), columns=range(1, 6)).round(3).to_string())

b_pois_ex, se_pois_ex, _, _ = gee_pa(hie["mdu"], Z, hie["id"], hie["year"], poisson_family, "exchangeable")
gee_pois = sm.GEE(hie["mdu"].to_numpy(float), Z, groups=hie["id"].to_numpy(), family=poisson_family,
                  cov_struct=sm.cov_struct.Exchangeable()).fit(start_params=b_pois_ex.to_numpy())
print("\nPopulation-averaged Poisson, exchangeable correlation: gee_pa and statsmodels GEE")
print(pd.DataFrame({"gee_pa b": b_pois_ex, "gee_pa se": se_pois_ex, "GEE b": gee_pois.params,
                    "GEE se": gee_pois.bse}).round(4).to_string())

effect_95 = np.exp(pois_pool.params["lcoins"] * np.log(96)) - 1
print(f"\nPredicted change in visits, lcoins = ln(96) relative to lcoins = 0 (pooled Poisson): {100 * effect_95:.1f}%")

# %% [markdown]
# ค่าสัมประสิทธิ์ของ `lcoins` เท่ากับ -0.0808 ใน pooled Poisson และ -0.0804 ใน PA Poisson แบบ unstructured ค่านี้วัดการเปลี่ยนแปลงของลอการิทึมของจำนวนครั้งที่คาดหมายเมื่อ `lcoins` เพิ่มขึ้น 1 หน่วย และตีความเป็นความยืดหยุ่นต่ออัตราร่วมจ่ายบวก 1 ได้เฉพาะในแผนที่ `idp` เท่ากับ 0 เมื่อเปรียบเทียบค่าสูงสุดของ `lcoins` (4.5643) กับค่าต่ำสุด (0) แบบจำลองพยากรณ์ว่าจำนวนครั้งที่พบแพทย์ต่ำกว่าประมาณร้อยละ 30.8 ผลนี้สอดคล้องกับกลไกทางเศรษฐศาสตร์ที่อุปสงค์ต่อบริการทางการแพทย์ลดลงเมื่อราคาที่ผู้ป่วยจ่ายสูงขึ้น
#
# ค่าสัมประสิทธิ์ของ `female` เท่ากับ 0.1718 หมายความว่า ผู้หญิงมีจำนวนครั้งที่คาดหมายสูงกว่าผู้ชายประมาณร้อยละ 18.7 เมื่อปัจจัยอื่นเท่ากัน ดัชนีโรคเรื้อรังที่สูงขึ้น 1 หน่วยสัมพันธ์กับจำนวนครั้งที่สูงขึ้นประมาณร้อยละ 3.5 และขนาดครอบครัวที่ใหญ่ขึ้นร้อยละ 10 สัมพันธ์กับจำนวนครั้งที่ลดลงประมาณร้อยละ 1.4 ค่าสัมประสิทธิ์ทั้ง 3 ค่าแตกต่างจากศูนย์อย่างมีนัยสำคัญทางสถิติที่ระดับ 0.01 ส่วนค่าสัมประสิทธิ์ของ `age` และ `child` เป็นบวกและแตกต่างจากศูนย์อย่างมีนัยสำคัญทางสถิติที่ระดับ 0.05
#
# cluster-robust standard error มีค่าประมาณ 3 ถึง 5 เท่าของ default standard error การใช้ default standard error กับข้อมูลชุดนี้จึงทำให้สรุปผลผิดได้ง่าย
#
# การตีความ `lcoins` มีข้อควรระวัง ตามที่แสดงในหัวข้อ 2.1 ตัวแปรนี้มิได้คำนวณจาก `coins` โดยตรงในทุกแผน ค่าร้อยละ 30.8 จึงเป็นการเปรียบเทียบระหว่างค่าสูงสุดกับค่าต่ำสุดของ `lcoins` ตามแบบจำลอง มิใช่ผลที่สังเกตได้จากการเปรียบเทียบแผน 2 แผนโดยตรง

# %% [markdown]
# ### Fixed-effects Poisson
#
# แบบจำลองกำหนดผลเฉพาะบุคคลแบบคูณ $E[y_{it}\mid \alpha_i, x_{i1},\dots,x_{iT_i}] = \alpha_i\exp(x_{it}'\beta)$ การกำหนดเงื่อนไขบนผลรวม $\sum_t y_{it}$ กำจัด $\alpha_i$ และให้ likelihood แบบพหุนาม (multinomial)
#
# $$ \ln L(\beta) = \sum_i\Big[\ln\Gamma\Big(1+\sum_t y_{it}\Big) - \sum_t\ln\Gamma(1+y_{it}) + \sum_t y_{it}\ln p_{it}\Big], \qquad p_{it} = \frac{\exp(x_{it}'\beta)}{\sum_s\exp(x_{is}'\beta)} $$
#
# ตัวประมาณค่านี้คงเส้นคงวาเมื่อระบุค่าคาดหมายถูกต้องและตัวแปรอธิบายเป็น strictly exogenous โดยไม่ต้องอาศัยข้อสมมติว่าข้อมูลมีการแจกแจง Poisson แต่ต้องใช้ cluster-robust standard error ตัวแปรที่คงที่ตามเวลาตัดกันระหว่างเศษและส่วนของ $p_{it}$ จึงประมาณค่าไม่ได้เช่นเดียวกับ FE logit
#
# บุคคลที่ไม่ให้ข้อมูลคือผู้ที่มีข้อมูลเพียง 1 ปีและผู้ที่มีผลรวมของ `mdu` เท่ากับศูนย์ ส่วนผู้ที่มีจำนวนครั้งเท่ากันทุกปีและมากกว่าศูนย์ยังให้ข้อมูล เพราะแบบจำลองต้องอธิบายว่าเหตุใดจำนวนครั้งจึงไม่เปลี่ยนแปลงเมื่อตัวแปรอธิบายเปลี่ยน `ConditionalPoisson` ของ statsmodels ตัดบุคคลกลุ่มนี้ออก ผลจึงต่างจาก Stata เล็กน้อย เซลล์ต่อไปใช้ฟังก์ชัน `fe_poisson` ซึ่งใช้ตัวอย่างเดียวกับ Stata และแสดงผลของ `ConditionalPoisson` เพื่อเปรียบเทียบ
#
# | Stata | Python |
# | --- | --- |
# | `xtpoisson mdu ..., fe` | `fe_poisson(...)` หรือ `ConditionalPoisson(y, X, groups=id).fit()` |
# | `xtpoisson mdu ..., fe vce(boot, reps(400) seed(10101) nodots)` | cluster-robust sandwich variance ใน `fe_poisson` |

# %%
def fe_poisson(y, X, entity, tol=1e-10):
    """Conditional fixed-effects Poisson: คืนค่าสัมประสิทธิ์ standard error แบบ default และแบบ cluster-robust log likelihood และเมทริกซ์ความแปรปรวน"""
    y, x = np.asarray(y, float), X.to_numpy(float)
    _, g = np.unique(np.asarray(entity), return_inverse=True)
    n_g, k = g.max() + 1, x.shape[1]
    total = np.bincount(g, y)
    b = np.zeros(k)
    for _ in range(100):
        e = np.exp(x @ b)
        p = e / np.bincount(g, e)[g]
        mu = total[g] * p
        deviation = x - np.column_stack([np.bincount(g, p * x[:, j])[g] for j in range(k)])
        info = (deviation * mu[:, None]).T @ deviation
        step = np.linalg.solve(info, deviation.T @ (y - mu))
        b = b + step
        if np.abs(step).max() < tol:
            break
    info_inv = np.linalg.inv(info)
    score = np.column_stack([np.bincount(g, (y - mu) * deviation[:, j]) for j in range(k)])
    v_cluster = info_inv @ (score.T @ score) @ info_inv * n_g / (n_g - 1)
    loglik = gammaln(total + 1).sum() - gammaln(y + 1).sum() + (y * np.log(p)).sum()
    as_series = lambda values: pd.Series(values, X.columns)
    return (as_series(b), as_series(np.sqrt(np.diag(info_inv))), as_series(np.sqrt(np.diag(v_cluster))), loglik,
            pd.DataFrame(info_inv, X.columns, X.columns))


by_id = hie.groupby("id")["mdu"]
use = hie[(by_id.transform("size") > 1) & (by_id.transform("sum") > 0)]
b_pois_fe, se_pois_fe, se_pois_fe_rob, ll_fe, v_pois_fe = fe_poisson(use["mdu"], use[xfe], use["id"])
show(coef_table(b_pois_fe, se_pois_fe, xfe), "Fixed-effects Poisson, default standard errors")
joint_test(b_pois_fe, v_pois_fe, xfe)
show(coef_table(b_pois_fe, se_pois_fe_rob, xfe), "Fixed-effects Poisson, cluster-robust standard errors")
print(f"log likelihood = {ll_fe:.3f}, individuals = {use['id'].nunique()}, observations = {len(use)}")

with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # คำสั่งนี้แจ้งจำนวนกลุ่มที่ตัดออกเป็นคำเตือน
    cond_poisson = ConditionalPoisson(use["mdu"].to_numpy(float), use[xfe].to_numpy(float),
                                      groups=use["id"].to_numpy()).fit(start_params=b_pois_fe.to_numpy())
print("\nConditionalPoisson of statsmodels (drops individuals with constant mdu)")
print(pd.DataFrame({"Coef.": cond_poisson.params, "Std.Err.": cond_poisson.bse}, index=xfe).round(3).to_string())

# %% [markdown]
# การประมาณค่าใช้บุคคล 4,977 คนและ 17,791 ค่าสังเกต เมื่อใช้ default standard error ค่าสัมประสิทธิ์ของ `age` (p-value 0.004) และ `child` (p-value 0.015) แตกต่างจากศูนย์อย่างมีนัยสำคัญทางสถิติที่ระดับ 0.05 แต่เมื่อใช้ cluster-robust standard error ค่าสัมประสิทธิ์ทั้ง 3 ค่าไม่แตกต่างจากศูนย์อย่างมีนัยสำคัญทางสถิติที่ระดับดังกล่าว ข้อสรุปจึงขึ้นกับการเลือก standard error และแบบ cluster-robust มีความเหมาะสมมากกว่าเมื่อข้อมูลมี overdispersion
#
# ค่าสัมประสิทธิ์ของ `age` เท่ากับ -0.0112 หมายความว่า เมื่อบุคคลเดิมมีอายุเพิ่มขึ้น 1 ปี จำนวนครั้งที่คาดหมายลดลงประมาณร้อยละ 1.1 ค่านี้รวมการเปลี่ยนแปลงตามปีของการทดลองไว้ด้วย ส่วนค่าของ `lfam` เท่ากับ 0.0877 คือความยืดหยุ่นของจำนวนครั้งที่พบแพทย์ต่อขนาดครอบครัว อย่างไรก็ตาม cluster-robust standard error ที่สูงทำให้ยังสรุปทิศทางของผลไม่ได้
#
# สไลด์บรรยาย (ไฟล์ PDF) หน้า 56 ใช้ bootstrap 400 รอบใน Stata และได้ standard error ของ `age`, `lfam` และ `child` เท่ากับ 0.0089, 0.1158 และ 0.0818 ค่าจากสูตร sandwich ในเซลล์ข้างต้นเท่ากับ 0.0092, 0.1161 และ 0.0786 ทั้ง 2 วิธีจึงให้ค่าใกล้กันและได้ข้อสรุปเดียวกัน

# %% [markdown]
# ### Random-effects Poisson และการเปรียบเทียบ
#
# RE Poisson มี 2 แบบตามการแจกแจงของ $\alpha_i$ แบบแรกกำหนดการแจกแจงแกมมา ซึ่งทำให้ likelihood มีรูปแบบปิด แบบที่ 2 กำหนดให้ลอการิทึมของ $\alpha_i$ มีการแจกแจงปกติและต้องใช้การอินทิเกรตเชิงตัวเลข ทั้ง 2 แบบต้องอาศัยข้อสมมติว่า $\alpha_i$ เป็นอิสระจากตัวแปรอธิบาย
#
# สำหรับแบบแกมมา กำหนดให้ $\alpha_i$ มีค่าเฉลี่ยเท่ากับ 1 และความแปรปรวนเท่ากับ $\eta$ ให้ $\mu_{it}=\exp(\alpha + x_{it}'\beta)$ และ $m = 1/\eta$ likelihood ของบุคคล $i$ คือ
#
# $$ L_i = \Big[\prod_t \frac{\mu_{it}^{y_{it}}}{y_{it}!}\Big]\,\frac{\Gamma\big(m+\sum_t y_{it}\big)}{\Gamma(m)}\, m^{m}\Big(m+\sum_t\mu_{it}\Big)^{-\left(m+\sum_t y_{it}\right)} $$
#
# | Stata | Python |
# | --- | --- |
# | `xtpoisson mdu ..., re` | `newton_ml(poisson_gamma, start, names)` |
# | `xtpoisson mdu ..., re vce(boot, reps(400) seed(10101) nodots)` | cluster-robust variance จาก `newton_ml` |
# | `xtpoisson mdu ..., re normal` | `re_normal(y, X, id, poisson_density, start)` |
#
# Stata ใช้ชื่อ `alpha` แทน $\eta$ สไลด์บรรยาย (ไฟล์ PDF) หน้า 55 ใช้ bootstrap 400 รอบกับแบบแกมมา ส่วนเซลล์ต่อไปใช้สูตร cluster-robust ซึ่งให้ค่าใกล้เคียงกันและใช้เวลาน้อยกว่า

# %%
_, first_row, person_no = np.unique(hie["id"].to_numpy(), return_index=True, return_inverse=True)
visits_it, x_it = hie["mdu"].to_numpy(float), Z.to_numpy(float)
visits_i = np.add.reduceat(visits_it, first_row)


def poisson_gamma(q, update=False):
    """log likelihood และ score รายบุคคลของ RE Poisson ที่ผลเฉพาะบุคคลมีการแจกแจงแกมมา"""
    m = np.exp(-q[-1])
    eta = x_it @ q[:-1]
    mu = np.exp(eta)
    mu_i = np.add.reduceat(mu, first_row)
    loglik = (np.add.reduceat(visits_it * eta - gammaln(visits_it + 1), first_row) + gammaln(m + visits_i) - gammaln(m)
              + m * np.log(m) - (m + visits_i) * np.log(m + mu_i))
    ratio = (m + visits_i) / (m + mu_i)
    d_beta = np.add.reduceat((visits_it - ratio[person_no] * mu)[:, None] * x_it, first_row, axis=0)
    d_m = digamma(m + visits_i) - digamma(m) + np.log(m) + 1 - np.log(m + mu_i) - ratio
    return loglik, np.column_stack([d_beta, -m * d_m])


def poisson_density(y, eta, _):
    mu = np.exp(eta)
    return y * eta - mu - gammaln(y + 1), y - mu, None


start_pois = np.append(pois_pool.params, 0.0)
b_pois_g, v_pois_g, v_pois_g_rob, ll_pois_g = newton_ml(poisson_gamma, start_pois, list(Z.columns) + ["ln_alpha"])
b_pois_n, v_pois_n, _, ll_pois_n = re_normal(hie["mdu"], Z, hie["id"], poisson_density, start_pois)
for title, b, v, ll_re in (("gamma", b_pois_g, v_pois_g, ll_pois_g), ("normal", b_pois_n, v_pois_n, ll_pois_n)):
    show(coef_table(b[Z.columns], std_err(v)[Z.columns], Z.columns), f"Random-effects Poisson, {title} distribution, default standard errors")
    print(f"log likelihood = {ll_re:.3f}")
    joint_test(b, v, xlist)
print(f"\nalpha (gamma) = {np.exp(b_pois_g['ln_alpha']):.4f}, sigma_u (normal) = {np.exp(b_pois_n['ln_sigma_u']):.4f}")

print("\nPanel Poisson estimators")
print(side_by_side({"POOLED": (pois_pool.params, se_pois_pool), "PA_UNSTR": (b_pois_un, se_pois_un),
                    "PA_EXCH": (b_pois_ex, se_pois_ex), "RE_G": (b_pois_g, std_err(v_pois_g)),
                    "RE_G_rob": (b_pois_g, std_err(v_pois_g_rob)), "RE_N": (b_pois_n, std_err(v_pois_n)),
                    "FE": (b_pois_fe, se_pois_fe), "FE_rob": (b_pois_fe, se_pois_fe_rob)}, xlist + ["const"]))

# %% [markdown]
# ในตารางเปรียบเทียบ `RE_G` คือการแจกแจงแกมมา `RE_N` คือการแจกแจงปกติ และชื่อที่ลงท้ายด้วย `_rob` ใช้ cluster-robust standard error ค่าสัมประสิทธิ์ของ pooled, PA และ RE แบบแกมมาใกล้เคียงกันมากกว่ากรณี logit เหตุผลคือ เมื่อผลเฉพาะบุคคลเป็นแบบคูณและมีค่าคาดหมายแบบมีเงื่อนไขที่ไม่ขึ้นกับตัวแปรอธิบาย การเฉลี่ย $\alpha_i$ ออกจากค่าคาดหมายแบบเอกซ์โพเนนเชียลเปลี่ยนเฉพาะค่าคงที่ ค่าสัมประสิทธิ์ความชันจึงมีความหมายเดียวกัน อย่างไรก็ตาม RE ที่ใช้การแจกแจงปกติให้ค่าของ `lcoins` เท่ากับ -0.1145 เทียบกับ -0.0878 ของการแจกแจงแกมมา ผลของ RE จึงขึ้นกับข้อสมมติเรื่องการแจกแจงของผลเฉพาะบุคคล
#
# ค่าคงที่ของ RE ทั้ง 2 แบบต่างกันมาก คือ 0.2873 เทียบกับ 0.7574 สาเหตุสำคัญคือการกำหนดมาตรฐานของ $\alpha_i$ แบบแกมมากำหนดค่าเฉลี่ยของ $\alpha_i$ เท่ากับ 1 ขณะที่แบบปกติกำหนดค่าเฉลี่ยของ $\ln\alpha_i$ เท่ากับ 0 ค่าคงที่ของ 2 แบบจึงเปรียบเทียบกันโดยตรงไม่ได้
#
# ส่วน FE ให้ค่าของ `age` และ `lfam` ที่มีเครื่องหมายต่างจากวิธีอื่น แต่ค่าเหล่านี้มี standard error สูงและไม่แตกต่างจากศูนย์อย่างมีนัยสำคัญทางสถิติที่ระดับ 0.05 เมื่อใช้ cluster-robust standard error

# %% [markdown]
# ## 2.5 แบบจำลอง negative binomial
#
# แบบจำลอง negative binomial (NB2) ผ่อนคลายข้อสมมติเรื่องความแปรปรวนของ Poisson โดยเพิ่มพารามิเตอร์ $\alpha$ ซึ่งวัด overdispersion พารามิเตอร์นี้เป็นคนละตัวกับผลเฉพาะบุคคล $\alpha_i$
#
# $$ E[y\mid x] = \mu = \exp(x'\beta), \qquad \mathrm{Var}[y\mid x] = \mu + \alpha\mu^2 $$
#
# เมื่อ $\alpha$ เท่ากับศูนย์ แบบจำลองกลายเป็น Poisson พารามิเตอร์ $\alpha$ ต้องประมาณร่วมกับ $\beta$ ด้วย maximum likelihood คำสั่ง `sm.GLM` กับ `families.NegativeBinomial()` กำหนด $\alpha$ เป็นค่าคงที่ที่ผู้ใช้ระบุ จึงไม่เทียบเท่ากับ `nbreg` หากไม่ได้ใส่ค่าที่ประมาณแล้ว บทนี้ใช้ `sm.NegativeBinomial` ซึ่งประมาณ $\alpha$ พร้อมกับ $\beta$
#
# ความคงเส้นคงวาของ $\hat\beta$ ต้องอาศัยข้อสมมติว่าระบุค่าคาดหมายแบบมีเงื่อนไขถูกต้องและตัวแปรอธิบายไม่สัมพันธ์กับผลเฉพาะบุคคล เช่นเดียวกับ pooled Poisson ส่วนการคำนวณความน่าจะเป็นของจำนวนครั้งแต่ละค่าต้องอาศัยข้อสมมติเพิ่มเติมว่าข้อมูลมีการแจกแจง negative binomial ค่าสัมประสิทธิ์ตีความเช่นเดียวกับ Poisson เพราะค่าคาดหมายมีรูปแบบเดียวกัน
#
# | Stata | Python |
# | --- | --- |
# | `nbreg mdu ...` | `sm.NegativeBinomial(y, X).fit()` |
# | `nbreg mdu ..., vce(robust)` | `.fit(cov_type="HC0")` |
# | `nbreg mdu ..., cluster(id)` | `.fit(cov_type="cluster", ...)` |
# | `xtnbreg mdu ..., pa corr(exch) vce(robust)` | `gee_pa(..., sm.families.NegativeBinomial(alpha=1.0), "exchangeable")` |
# | `xtnbreg mdu ..., re` และ `xtnbreg mdu ..., fe` | `newton_ml(nb_random, ...)` และ `newton_ml(nb_fixed, ...)` |
#
# คำสั่ง `xtnbreg, pa` ของ Stata กำหนด $\alpha$ ของฟังก์ชันความแปรปรวนเท่ากับ 1 ความคงเส้นคงวาของ $\hat\beta$ ในกรณีนี้ขึ้นกับการระบุค่าคาดหมายถูกต้อง มิได้ขึ้นกับค่า $\alpha$
#
# แบบจำลอง random effects และ fixed effects ของคำสั่ง `xtnbreg` ใช้ผลเฉพาะบุคคล $\delta_i$ ซึ่งกำหนดทั้งค่าเฉลี่ยและ dispersion กล่าวคือ อัตราส่วนของความแปรปรวนต่อค่าเฉลี่ยเท่ากับ $1+\delta_i$ ให้ $\lambda_{it}=\exp(\alpha + x_{it}'\beta)$
#
# $$ E[y_{it}\mid x_{it},\delta_i] = \delta_i\lambda_{it}, \qquad \mathrm{Var}[y_{it}\mid x_{it},\delta_i] = \delta_i\lambda_{it}(1+\delta_i) $$
#
# แบบ random effects กำหนดให้ $1/(1+\delta_i)$ มีการแจกแจงเบตาที่มีพารามิเตอร์ $r$ และ $s$ และเป็นอิสระจากตัวแปรอธิบาย ส่วนแบบ fixed effects กำหนดเงื่อนไขบนผลรวม $\sum_t y_{it}$ เพื่อกำจัด $\delta_i$ ทั้ง 2 แบบมี likelihood ในรูปแบบปิดซึ่งประกอบด้วยฟังก์ชันแกมมา

# %%
nb_model = sm.NegativeBinomial(hie["mdu"], Z)
nb = nb_model.fit(disp=0, method="newton", maxiter=100)
nb_hc = nb_model.fit(disp=0, method="newton", maxiter=100, cov_type="HC0")
nb_cl, se_nb_cl = ml_cluster(nb_model, method="newton", maxiter=100)
se_nb_hc = nb_hc.bse * np.sqrt(len(hie) / (len(hie) - 1))
print("Pooled negative binomial: coefficients and three kinds of standard errors")
print(pd.DataFrame({"Coef.": nb.params, "Default SE": nb.bse, "Robust SE": se_nb_hc,
                    "Cluster SE": se_nb_cl}).to_string(float_format=lambda v: f"{v:.7f}"))
lr_alpha = 2 * (nb.llf - pois_pool.llf)
print(f"\nlog likelihood = {nb.llf:.3f}, LR chi2(6) = {nb.llr:.2f}, pseudo R2 = {nb.prsquared:.4f}")
print(f"alpha = {nb.params['alpha']:.4f}, ln(alpha) = {np.log(nb.params['alpha']):.7f} "
      f"(default SE {nb.bse['alpha'] / nb.params['alpha']:.6f})")
print("Joint test with cluster-robust variance:")
joint_test(nb_cl.params, nb_cl.cov_params() * G2 / (G2 - 1), xlist)
print(f"LR test of alpha = 0: chibar2(01) = {lr_alpha:.1f}, p-value = {0.5 * stats.chi2.sf(lr_alpha, 1):.4f}")

b_nb_pa, se_nb_pa, _, _ = gee_pa(hie["mdu"], Z, hie["id"], hie["year"], sm.families.NegativeBinomial(alpha=1.0), "exchangeable")
print("\nPooled and population-averaged estimators for counts")
print(side_by_side({"POISSON": (pois_pool.params, se_pois_pool), "NB": (nb.params, se_nb_cl),
                    "PPA_EXCH": (b_pois_ex, se_pois_ex), "NBPA_EXCH": (b_nb_pa, se_nb_pa)}, xlist + ["const"]))

# %%
def nb_random(q, update=False):
    """log likelihood และ score รายบุคคลของ negative binomial แบบ random effects"""
    lam = np.exp(x_it @ q[:-2])
    r, s, lam_i = np.exp(q[-2]), np.exp(q[-1]), np.add.reduceat(lam, first_row)
    loglik = (gammaln(r + s) + gammaln(r + lam_i) + gammaln(s + visits_i) - gammaln(r) - gammaln(s)
              - gammaln(r + s + lam_i + visits_i)
              + np.add.reduceat(gammaln(lam + visits_it) - gammaln(lam) - gammaln(visits_it + 1), first_row))
    last = digamma(r + s + lam_i + visits_i)
    d_lam = (digamma(r + lam_i) - last)[person_no] + digamma(lam + visits_it) - digamma(lam)
    d_beta = np.add.reduceat((lam * d_lam)[:, None] * x_it, first_row, axis=0)
    d_r = r * (digamma(r + s) + digamma(r + lam_i) - digamma(r) - last)
    d_s = s * (digamma(r + s) + digamma(s + visits_i) - digamma(s) - last)
    return loglik, np.column_stack([d_beta, d_r, d_s])


y_use, x_use = use["mdu"].to_numpy(float), Z.loc[use.index].to_numpy(float)
_, first_use, no_use = np.unique(use["id"].to_numpy(), return_index=True, return_inverse=True)
total_use = np.add.reduceat(y_use, first_use)


def nb_fixed(q, update=False):
    """log likelihood และ score รายบุคคลของ negative binomial แบบ fixed effects ที่กำหนดเงื่อนไขบนผลรวม"""
    lam = np.exp(x_use @ q)
    lam_i = np.add.reduceat(lam, first_use)
    loglik = (gammaln(lam_i) + gammaln(total_use + 1) - gammaln(lam_i + total_use)
              + np.add.reduceat(gammaln(lam + y_use) - gammaln(lam) - gammaln(y_use + 1), first_use))
    d_lam = (digamma(lam_i) - digamma(lam_i + total_use))[no_use] + digamma(lam + y_use) - digamma(lam)
    return loglik, np.add.reduceat((lam * d_lam)[:, None] * x_use, first_use, axis=0)


b_nb_re, v_nb_re, _, ll_nb_re = newton_ml(nb_random, np.append(pois_pool.params, [0.0, 0.0]), list(Z.columns) + ["ln_r", "ln_s"])
b_nb_fe, v_nb_fe, _, ll_nb_fe = newton_ml(nb_fixed, pois_pool.params, list(Z.columns))
print("Negative binomial panel estimators, default standard errors")
print(side_by_side({"NB_RE": (b_nb_re, std_err(v_nb_re)), "NB_FE": (b_nb_fe, std_err(v_nb_fe))},
                   xlist + ["const", "ln_r", "ln_s"]))
print(f"log likelihood: RE = {ll_nb_re:.3f}, FE = {ll_nb_fe:.3f}; observations: RE = {len(hie)}, FE = {len(use)}")

# %% [markdown]
# ค่าประมาณของ $\alpha$ เท่ากับ 1.2997 และการทดสอบ likelihood ratio ปฏิเสธสมมติฐานว่า $\alpha$ เท่ากับศูนย์ที่ระดับนัยสำคัญ 0.01 ข้อมูลจึงมี overdispersion แม้ควบคุมตัวแปรอธิบายแล้ว p-value ของการทดสอบนี้คำนวณจากครึ่งหนึ่งของการแจกแจงไคสแควร์ เพราะค่า 0 อยู่ที่ขอบของพื้นที่พารามิเตอร์ ทั้งนี้ การทดสอบถือว่าค่าสังเกตเป็นอิสระต่อกัน จึงเป็นเพียงข้อบ่งชี้เมื่อใช้กับข้อมูลพาเนล
#
# ค่าสัมประสิทธิ์ของ `lcoins` เท่ากับ -0.0855 ใน pooled negative binomial และ -0.0865 ใน PA negative binomial ซึ่งใกล้เคียงกับ pooled Poisson (-0.0808) และ PA Poisson (-0.0815) ค่า -0.0855 หมายความว่า เมื่อ `lcoins` เพิ่มขึ้นประมาณ 0.1 ซึ่งเทียบเท่ากับอัตราร่วมจ่ายบวก 1 ที่เพิ่มขึ้นร้อยละ 10 เฉพาะในแผนที่ `idp` เท่ากับ 0 จำนวนครั้งที่คาดหมายลดลงประมาณร้อยละ 0.8 การเลือกระหว่าง Poisson กับ negative binomial จึงมีผลต่อค่านี้น้อย
#
# ข้อดีของ negative binomial อยู่ที่การอธิบายการแจกแจงของจำนวนครั้งได้ดีขึ้น ดังที่ log likelihood เพิ่มจาก -62579.401 เป็น -43403.178 อย่างไรก็ตาม การเปลี่ยนมาใช้ negative binomial ไม่ได้แก้ปัญหาสหสัมพันธ์ภายในบุคคล standard error แบบ cluster-robust ของ `lcoins` เท่ากับ 0.0080 ขณะที่ default standard error เท่ากับ 0.0045
#
# ค่าสัมประสิทธิ์ของ `lcoins` จาก negative binomial แบบ random effects เท่ากับ -0.1073 และจากแบบ fixed effects เท่ากับ -0.0885 ทั้ง 2 ค่ามีเครื่องหมายเดียวกับวิธีอื่น ส่วนค่าของ `lfam` จากแบบ fixed effects ใกล้ศูนย์และไม่แตกต่างจากศูนย์อย่างมีนัยสำคัญทางสถิติที่ระดับ 0.05 ทั้งนี้ คำสั่ง `xtnbreg` แบบ `re` และ `fe` ที่แสดงแยกเดี่ยวใน do-file ไม่รวม `lcoins` ตามสไลด์บรรยาย (ไฟล์ PDF) ขณะที่ตารางเปรียบเทียบใน do-file และ notebook นี้รวมตัวแปรดังกล่าว เช่นเดียวกับสไลด์ HTML ของบท ซึ่งกำหนด `$xlist` ให้มี `lcoins`
#
# negative binomial แบบ fixed effects ให้ค่าสัมประสิทธิ์ของตัวแปรที่คงที่ตามเวลา เช่น `lcoins` ได้ ซึ่งต่างจาก FE logit และ FE Poisson เหตุผลคือ $\delta_i$ กำหนดทั้งค่าเฉลี่ยและ dispersion ขณะที่ตัวแปรอธิบายอยู่ใน $\lambda_{it}$ ซึ่งเป็นพารามิเตอร์ของฟังก์ชันแกมมาใน likelihood การกำหนดเงื่อนไขบนผลรวมจึงกำจัด $\delta_i$ ได้ แต่ไม่ได้ตัดตัวแปรที่คงที่ตามเวลาออก ต่างจาก FE Poisson ซึ่งตัวแปรเหล่านี้ตัดกันหมด วิธีนี้จึงไม่ได้ควบคุมลักษณะเฉพาะบุคคลที่คงที่ตามเวลาในความหมายเดียวกับ FE วิธีอื่น หากต้องการควบคุมลักษณะดังกล่าว FE Poisson พร้อม cluster-robust standard error มีข้อสมมติที่อ่อนกว่า

# %% [markdown]
# # สรุปท้ายบท
#
# ข้อมูลพาเนลช่วยแยกความแตกต่างระหว่างบุคคลออกจากการเปลี่ยนแปลงของบุคคลเดียวกัน ตัวประมาณค่าแต่ละแบบใช้ความผันแปร 2 ส่วนนี้ต่างกัน จึงให้ผลต่างกันได้มาก ในข้อมูลค่าจ้าง ค่าสัมประสิทธิ์ของประสบการณ์อยู่ระหว่าง 0.0382 ของวิธี between ถึง 0.1171 ของวิธี first differences และค่าสัมประสิทธิ์ของการศึกษาอยู่ระหว่าง 0.0738 ถึง 0.1117
#
# การอนุมานกับข้อมูลพาเนลควรใช้ cluster-robust standard error ที่จัดกลุ่มตามบุคคล เพราะค่าคลาดเคลื่อนของบุคคลเดียวกันสัมพันธ์กันสูง การทดสอบ Hausman ทั้งแบบ `sigmamore` และแบบ robust ปฏิเสธข้อสมมติของ random effects ในข้อมูลชุดนี้ FE จึงเหมาะสมกว่าสำหรับตัวแปรที่เปลี่ยนแปลงตามเวลา แต่ FE ประมาณผลของการศึกษาไม่ได้ และไม่สามารถแยกผลของประสบการณ์จากแนวโน้มของค่าจ้างตามเวลา
#
# ในแบบจำลองไม่เชิงเส้น pooled และ PA วัดผลเฉลี่ยในประชากร ส่วน RE วัดผลที่กำหนดให้ลักษณะเฉพาะบุคคลคงที่ ขนาดของสัมประสิทธิ์ logit จาก 2 กลุ่มนี้จึงเปรียบเทียบกันโดยตรงไม่ได้ วิธี FE ใช้ได้กับ logit และ Poisson โดยการกำหนดเงื่อนไข แต่ประมาณค่าได้เฉพาะสัมประสิทธิ์ของตัวแปรอธิบายที่เปลี่ยนแปลงตามเวลา นอกจากนี้ FE logit ใช้ข้อมูลเฉพาะบุคคลที่ตัวแปรตามมีการเปลี่ยนแปลง ส่วน FE Poisson ใช้บุคคลที่มีข้อมูลตั้งแต่ 2 ปีขึ้นไปและมีผลรวมของตัวแปรตามมากกว่าศูนย์ สำหรับข้อมูล RAND ทุกวิธีที่ประมาณผลของ `lcoins` ได้ให้ข้อสรุปในทิศทางเดียวกันว่า ค่า `lcoins` ที่สูงขึ้นสัมพันธ์กับการใช้บริการทางการแพทย์ที่ลดลง

# %% [markdown]
# # แบบฝึกหัดท้ายบท
#
# 1. เพิ่มตัวแปรหุ่นของปี `tdum2` ถึง `tdum7` ในแบบจำลอง fixed effects ของ `lwage` แล้วอธิบายว่าเหตุใดจึงประมาณค่าสัมประสิทธิ์ของ `exp` แยกจากผลของปีไม่ได้ (`PanelOLS` จะแจ้งข้อผิดพลาดว่าตัวแปรมีความสัมพันธ์เชิงเส้นสมบูรณ์ ให้ตัด `exp` ออกแล้วประมาณค่าใหม่) พร้อมทั้งเปรียบเทียบค่าสัมประสิทธิ์ของ `exp2` และ `wks` กับผลในหัวข้อ 1.6
# 2. เพิ่มตัวแปร `south`, `ms` (สถานภาพสมรส มีค่าเป็น 1 หากสมรส) และ `union` (มีค่าเป็น 1 หากค่าจ้างกำหนดโดยสัญญาสหภาพแรงงาน) ในแบบจำลอง pooled OLS, FE และ RE เปรียบเทียบค่าสัมประสิทธิ์และ standard error ของตัวแปรทั้ง 3 ตัว แล้วใช้ผลจาก `xtsum` และ `xttrans` อธิบายความแตกต่างที่พบ
# 3. ใช้ข้อมูลเฉพาะปีที่ 1 และปีที่ 2 ประมาณค่าด้วยวิธี within และวิธี first differences ที่ไม่มีค่าคงที่ แล้วแสดงว่าค่าสัมประสิทธิ์ของ 2 วิธีเท่ากัน
# 4. ประมาณค่า PA logit ของ `dmdu` ด้วย working correlation แบบ unstructured โดยใช้ฟังก์ชัน `gee_pa` เปรียบเทียบค่าสัมประสิทธิ์และ standard error กับแบบ exchangeable และอภิปรายว่าการเลือก working correlation มีผลต่อข้อสรุปหรือไม่
# 5. คำนวณค่าเฉลี่ยของ `mdu` ตามค่า 4 ค่าของ `lcoins` แล้วเปรียบเทียบกับค่าพยากรณ์จาก pooled Poisson อภิปรายว่ารูปแบบลอการิทึมของอัตราร่วมจ่ายเหมาะสมกับข้อมูลเพียงใด

# %% [markdown]
# # เอกสารอ้างอิง
#
# Angrist, J. D., & Pischke, J.-S. (2009). *Mostly harmless econometrics: An empiricist's companion*. Princeton University Press.
#
# Cameron, A. C., & Trivedi, P. K. (2009). *Microeconometrics using Stata*. Stata Press.
#
# Deb, P., & Trivedi, P. K. (2002). The structure of demand for health care: Latent class versus two-part models. *Journal of Health Economics, 21*(4), 601–625. https://doi.org/10.1016/S0167-6296(02)00008-5
