# MIT License
# Copyright (c) 2026 Tiraphap Fakthong
# See LICENSE file for full license text.

# %% [markdown]
# # บทที่ 4 การประมาณค่าด้วยตัวแปรเครื่องมือ (IV Estimation)
#
# **EC627 เศรษฐมิติจุลภาค (Microeconometrics)** · รศ.ดร.ถิรภาพ ฟักทอง · คณะเศรษฐศาสตร์ มหาวิทยาลัยธรรมศาสตร์
#
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tiraphap/EC627-Microeconometrics/blob/master/scripts/Chap4_IV.ipynb)

# %% [markdown]
# ## วัตถุประสงค์ของบท
#
# บทนี้ศึกษาการประมาณผลของตัวแปรอธิบายที่มีความสัมพันธ์กับตัวคลาดเคลื่อน (error term) ซึ่งเป็นกรณีที่ตัวประมาณค่ากำลังสองน้อยที่สุด (ordinary least squares: OLS) ไม่มีความสอดคล้อง (inconsistent) เมื่อศึกษาจบบท นักศึกษาสามารถอธิบายเงื่อนไขที่ทำให้ตัวแปรเครื่องมือ (instrumental variable: IV) ใช้ได้ และสามารถประมาณแบบจำลองด้วยวิธี two-stage least squares (2SLS), generalized method of moments (GMM), limited information maximum likelihood (LIML) และ jackknife IV (JIVE) ได้
#
# นอกจากนี้ นักศึกษาสามารถทดสอบความเป็นตัวแปรภายใน (endogeneity) ทดสอบเงื่อนไขส่วนเกิน (over-identifying restrictions) และวินิจฉัยปัญหาตัวแปรเครื่องมืออ่อน (weak instruments) พร้อมทั้งแปลความหมายของสถิติแต่ละตัวในขอบเขตที่ข้อสมมติรองรับ

# %% [markdown]
# ## ข้อมูลและแหล่งอ้างอิงหลัก
#
# ข้อมูลเป็นส่วนหนึ่งของการสำรวจ Medical Expenditure Panel Survey (MEPS) ของสหรัฐอเมริกา หน่วยสังเกตคือบุคคลอายุ 65 ปีขึ้นไป จำนวน 10,391 ราย ผู้สูงอายุกลุ่มนี้เกือบทั้งหมดได้รับความคุ้มครองจาก Medicare อยู่แล้ว ประกันสุขภาพที่นายจ้างหรือสหภาพแรงงานสนับสนุนจึงเป็นความคุ้มครองเสริม
#
# | ตัวแปร | ความหมาย | ประเภท |
# |---|---|---|
# | `ldrugexp` | ลอการิทึมธรรมชาติของรายจ่ายค่ายาตามใบสั่งแพทย์ที่ผู้ป่วยจ่ายเอง | ตัวแปรตาม |
# | `hi_empunion` | มีประกันสุขภาพจากนายจ้างหรือสหภาพแรงงาน (1 คือ มี) | ตัวแปรภายใน (ตัวแปรหุ่น) |
# | `totchr` | จำนวนโรคเรื้อรัง | ตัวแปรควบคุม |
# | `age` | อายุ (ปี) | ตัวแปรควบคุม |
# | `female` | เพศหญิง (1 คือ หญิง) | ตัวแปรควบคุม (ตัวแปรหุ่น) |
# | `blhisp` | ผิวดำหรือฮิสแปนิก (1 คือ ใช่) | ตัวแปรควบคุม (ตัวแปรหุ่น) |
# | `linc` | ลอการิทึมธรรมชาติของรายได้ครัวเรือนต่อปี (พันดอลลาร์) | ตัวแปรควบคุม |
# | `ssiratio` | สัดส่วนของรายได้จากระบบประกันสังคม (social security) ของบุคคลต่อรายได้จากทุกแหล่งของบุคคลนั้น | ตัวแปรเครื่องมือ |
# | `lowincome` | สถานะผู้มีรายได้น้อย (1 คือ ใช่) | ตัวแปรเครื่องมือ (ตัวแปรหุ่น) |
# | `multlc` | นายจ้างมีสถานประกอบการหลายแห่ง (multiple locations) | ตัวแปรเครื่องมือ (ตัวแปรหุ่น) |
# | `firmsz` | ขนาดการจ้างงานของกิจการ | ตัวแปรเครื่องมือ |
#
# เนื้อหาของบทอิงตาม Cameron and Trivedi (2009) บทที่ 6 และ Angrist and Pischke (2009) บทที่ 4

# %% [markdown]
# ## ขอบเขตของ notebook
#
# notebook นี้ครอบคลุมการวิเคราะห์หลักในสไลด์บรรยายบทที่ 4 ได้แก่ OLS, 2SLS, GMM, การทดสอบ Durbin-Wu-Hausman, การทดสอบ Hansen J, แบบจำลองที่ตัวแปรภายในเป็นตัวแปรหุ่น (`treatreg`), การวินิจฉัยตัวแปรเครื่องมืออ่อน, LIML และ JIVE คำสั่ง `treatreg`, `jive` และ `ivreg2` ของ Stata ไม่มีคำสั่งที่ตรงกันในไลบรารี Python ที่ใช้ จึงคำนวณจากสูตรของตัวประมาณค่าโดยตรง ส่วนค่าวิกฤตของ Stock-Yogo นำมาจากผลลัพธ์ของ Stata ในสไลด์บรรยาย (ไฟล์ PDF) หน้า 15 และ 16 หัวข้อที่ 9 ใช้การจำลองข้อมูลแสดงคุณสมบัติในตัวอย่างจำกัดของตัวประมาณค่า IV

# %% [markdown]
# ## วิธีใช้งานบน Google Colab
#
# ให้รันเซลล์ตามลำดับจากบนลงล่าง หรือเลือกเมนู Runtime แล้วเลือก Run all เซลล์คำสั่งแรกตรวจแพ็กเกจ `openpyxl` และ `linearmodels` และติดตั้งเฉพาะแพ็กเกจที่ Colab ยังไม่มี ส่วนไฟล์ข้อมูลจะดาวน์โหลดจาก repository ของวิชาโดยอัตโนมัติ หากดาวน์โหลดไม่สำเร็จ ให้อัปโหลดไฟล์ `Chap4_data.xlsx` ผ่านแถบ Files ทางซ้ายของหน้าจอ แล้วรันเซลล์อ่านข้อมูลอีกครั้ง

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

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels.iv import IV2SLS, IVGMM, IVLIML
from scipy import optimize, stats

# %% [markdown]
# ## 1. ข้อมูลและสถิติพรรณนา
#
# สถิติพรรณนาแสดงขนาดตัวอย่าง ช่วงของค่า และค่าที่ขาดหาย ซึ่งกำหนดกลุ่มตัวอย่างที่ใช้ประมาณค่าในทุกหัวข้อถัดไป ตัวแปร `linc` มีค่าขาดหายบางราย เนื่องจากไม่สามารถคำนวณลอการิทึมของรายได้ที่ไม่เป็นบวกได้ คำสั่ง `ivregress` และ `regress` ของ Stata ตัดหน่วยสังเกตเหล่านี้ออกโดยอัตโนมัติ ส่วนใน Python ผู้วิเคราะห์ต้องตัดออกเองก่อนประมาณค่า
#
# | Stata | Python |
# |---|---|
# | `global x2list totchr age female blhisp linc` | `x2list = [...]` |
# | `summarize ldrugexp hi_empunion $x2list` | `df[...].agg([...])` |
# | `summarize ssiratio lowincome multlc firmsz if linc!=.` | `df.dropna(subset=["linc"])[...]` |

# %%
df = pd.read_excel(data_path("Chap4_data.xlsx"))

dep_var = "ldrugexp"
endog_var = "hi_empunion"
x2list = ["totchr", "age", "female", "blhisp", "linc"]
z_all = ["ssiratio", "lowincome", "multlc", "firmsz"]


def summarize(data):
    """ตารางสถิติพรรณนารูปแบบเดียวกับคำสั่ง summarize"""
    table = data.agg(["count", "mean", "std", "min", "max"]).T
    table.columns = ["Obs", "Mean", "Std. Dev.", "Min", "Max"]
    table["Obs"] = table["Obs"].astype(int)
    return table


print("Dependent variable, endogenous regressor and controls (all observations)")
print(summarize(df[[dep_var, endog_var] + x2list]).round(4).to_string())

# กลุ่มตัวอย่างที่ใช้ประมาณค่า: ตัดหน่วยสังเกตที่ linc ขาดหาย
dfe = df.dropna(subset=["linc"])[[dep_var, endog_var] + x2list + z_all].astype(float).reset_index(drop=True)
n = len(dfe)

print("\nInstruments (observations with non-missing linc)")
print(summarize(dfe[z_all]).round(4).to_string())
print(f"\nEstimation sample: {n:,} observations")
print(f"Observations with ssiratio > 1: {(dfe['ssiratio'] > 1).sum()}")

# %% [markdown]
# ### การตีความสถิติพรรณนา
#
# กลุ่มตัวอย่างที่ใช้ประมาณค่ามี 10,089 ราย จากข้อมูลทั้งหมด 10,391 ราย ผู้สูงอายุราวร้อยละ 38 มีประกันสุขภาพจากนายจ้างหรือสหภาพแรงงาน และแต่ละรายมีโรคเรื้อรังเฉลี่ย 1.86 โรค ตัวแปรเครื่องมือ `ssiratio` มีค่าเฉลี่ย 0.5365 กล่าวคือ รายได้จากระบบประกันสังคมคิดเป็นราวร้อยละ 54 ของรายได้บุคคลโดยเฉลี่ย ส่วน `multlc` มีค่าเป็น 1 เพียงราวร้อยละ 6 ของกลุ่มตัวอย่าง ซึ่งอาจเป็นเพราะผู้สูงอายุส่วนใหญ่ไม่ได้ทำงานแล้ว ทั้งนี้ ค่าต่ำสุดของ `ldrugexp` เท่ากับ 0 ซึ่งหมายถึงรายจ่าย 1 ดอลลาร์ ข้อมูลชุดนี้จึงมีเฉพาะผู้ที่มีรายจ่ายค่ายาเป็นบวก และผลการประมาณค่าในบทนี้ไม่รวมผลของประกันต่อการตัดสินใจซื้อยา
#
# ทั้งนี้ `ssiratio` เป็นสัดส่วน ค่าจึงควรอยู่ระหว่าง 0 ถึง 1 แต่ข้อมูลมีค่าเกิน 1 จำนวน 21 ราย และมีค่าสูงสุด 9.25 ค่าดังกล่าวอาจเกิดจากความคลาดเคลื่อนในการวัดหรือรายได้แหล่งอื่นที่ติดลบ การวิเคราะห์ในบทนี้ใช้กลุ่มตัวอย่างทั้ง 10,089 ราย ซึ่งรวมหน่วยสังเกต 21 รายนี้ด้วย ส่วนแบบฝึกหัดท้ายบทให้พิจารณาผลของการตัดหน่วยสังเกตกลุ่มนี้ออก

# %%
def const_last(table):
    """เรียงตัวแปรภายในไว้แถวแรกและค่าคงที่ไว้แถวสุดท้าย"""
    names = [v for v in table.index if v not in (endog_var, "const")]
    return table.loc[[v for v in (endog_var,) if v in table.index] + names + ["const"]]


def reg_table(res):
    """ตารางผลการประมาณค่าจาก statsmodels: สัมประสิทธิ์, standard error, t, p-value และช่วงความเชื่อมั่น 95%"""
    ci = res.conf_int()
    return const_last(pd.DataFrame({"Coef.": res.params, "Robust SE": res.bse, "t": res.tvalues, "P>|t|": res.pvalues,
                                    "CI low": ci.iloc[:, 0], "CI high": ci.iloc[:, 1]}))


def iv_table(res):
    """ตารางผลการประมาณค่าจาก linearmodels ซึ่งใช้การแจกแจงปกติ จึงเรียกสถิติว่า z"""
    ci = res.conf_int()
    return const_last(pd.DataFrame({"Coef.": res.params, "Robust SE": res.std_errors, "z": res.tstats, "P>|z|": res.pvalues,
                                    "CI low": ci.iloc[:, 0], "CI high": ci.iloc[:, 1]}))


def estimates_table(results, digits=4):
    """ตารางเปรียบเทียบหลายแบบจำลอง: results คือ dict ของ (params, standard errors)"""
    order = [endog_var] + x2list + ["const"]
    rows, index = [], []
    for name in order:
        rows.append([f"{b[name]:.{digits}f}" for b, _ in results.values()])
        rows.append([f"({s[name]:.{digits}f})" for _, s in results.values()])
        index += [name, ""]
    return pd.DataFrame(rows, index=index, columns=list(results)).to_string()


y = dfe[dep_var]
X2 = sm.add_constant(dfe[x2list])   # ตัวแปรควบคุมและค่าคงที่
D = dfe[[endog_var]]                # ตัวแปรภายใน

# %% [markdown]
# ## 2. การประมาณค่าด้วย OLS
#
# ### แนวคิดและแบบจำลอง
#
# การประมาณค่าด้วย OLS เป็นจุดอ้างอิงสำหรับเปรียบเทียบกับตัวประมาณค่า IV แบบจำลองเชิงโครงสร้าง (structural equation) ของรายจ่ายค่ายาคือ
#
# $$ \mathit{ldrugexp}_i = \beta_1\,\mathit{hi\_empunion}_i + \mathbf{x}_{2i}'\boldsymbol{\beta}_2 + u_i $$
#
# โดย $\mathbf{x}_{2i}$ ประกอบด้วยค่าคงที่และตัวแปรควบคุม 5 ตัว พารามิเตอร์ที่สนใจคือ $\beta_1$ ซึ่งวัดผลของประกันสุขภาพต่อลอการิทึมของรายจ่ายค่ายาที่ผู้ป่วยจ่ายเอง
#
# ### ข้อสมมติ
#
# เงื่อนไขที่เพียงพอสำหรับความสอดคล้องของ OLS คือ $E(u_i \mid \mathit{hi\_empunion}_i, \mathbf{x}_{2i}) = 0$ ซึ่งทำให้ตัวแปรอธิบายทุกตัวไม่สัมพันธ์กับตัวคลาดเคลื่อน หากมีตัวแปรที่ไม่ได้สังเกตซึ่งกำหนดทั้งการมีประกันและรายจ่ายค่ายา ข้อสมมตินี้จะไม่เป็นจริง ตัวอย่างเช่น ผู้ที่คาดว่าจะมีรายจ่ายด้านสุขภาพสูงในอนาคตอาจเลือกงานที่ให้ประกันสุขภาพเสริมหลังเกษียณ กรณีนี้ $\text{Cov}(\mathit{hi\_empunion}_i, u_i) \neq 0$ และขีดจำกัดเชิงความน่าจะเป็น (probability limit) ของ OLS จะไม่เท่ากับ $\beta_1$ แม้ขนาดตัวอย่างจะใหญ่เพียงใด
#
# ### คำสั่งใน Stata และ Python
#
# | Stata | Python |
# |---|---|
# | `regress ldrugexp hi_empunion $x2list, vce(robust)` | `sm.OLS(y, X_ols).fit(cov_type="HC1", use_t=True)` |
#
# ตัวเลือก `HC1` คูณเมทริกซ์ความแปรปรวนด้วย $n/(n-k)$ โดย $k$ คือจำนวนพารามิเตอร์ในแบบจำลอง เช่นเดียวกับ `vce(robust)` ของ `regress` และ `use_t=True` กำหนดให้ใช้การแจกแจง t แทนการแจกแจงปกติ
#
# ### ความหมายของค่าที่พิมพ์
#
# คอลัมน์ Coef. แสดงค่าประมาณสัมประสิทธิ์ คอลัมน์ Robust SE แสดง standard error ซึ่งใช้ได้แม้ความแปรปรวนของตัวคลาดเคลื่อนไม่คงที่ (heteroskedasticity) คอลัมน์ t และ P>|t| ใช้ทดสอบสมมติฐานว่าสัมประสิทธิ์เท่ากับ 0 ส่วนคอลัมน์ CI low และ CI high แสดงขอบเขตของช่วงความเชื่อมั่นร้อยละ 95
#
# บรรทัดถัดจากตารางรายงานสถิติของทั้งแบบจำลอง สถิติ F ทดสอบสมมติฐานว่าสัมประสิทธิ์ความชันทั้ง 6 ตัวเท่ากับ 0 พร้อมกัน R-squared คือสัดส่วนความผันแปรของ `ldrugexp` ที่แบบจำลองอธิบายได้ และ Root MSE คือค่าประมาณส่วนเบี่ยงเบนมาตรฐานของตัวคลาดเคลื่อน บรรทัดสุดท้ายแปลงสัมประสิทธิ์ของ `hi_empunion` เป็นร้อยละด้วยสูตร $100(e^{\hat\beta_1}-1)$

# %%
X_ols = pd.concat([D, X2], axis=1)
ols = sm.OLS(y, X_ols).fit(cov_type="HC1", use_t=True)

print("OLS, dependent variable: ldrugexp")
print(reg_table(ols).round(4).to_string())
joint = ols.f_test(np.eye(7)[[X_ols.columns.get_loc(v) for v in [endog_var] + x2list]])
print(f"\nN = {n:,}   F({int(joint.df_num)}, {int(joint.df_denom)}) = {float(np.squeeze(joint.fvalue)):.2f}"
      f"   R-squared = {ols.rsquared:.4f}   Root MSE = {np.sqrt(ols.mse_resid):.4f}")
print(f"Implied difference in geometric mean of out-of-pocket drug spending: {100 * (np.exp(ols.params[endog_var]) - 1):.2f}%")

# %% [markdown]
# ### การตีความผลลัพธ์
#
# เมื่อควบคุมจำนวนโรคเรื้อรัง อายุ เพศ เชื้อชาติ และรายได้แล้ว ผู้มีประกันจากนายจ้างหรือสหภาพแรงงานมีค่าเฉลี่ยของ `ldrugexp` สูงกว่าผู้ที่ไม่มีประกันจากนายจ้างหรือสหภาพแรงงาน 0.0739 หน่วย กล่าวคือ ค่าเฉลี่ยเรขาคณิต (geometric mean) ของรายจ่ายสูงกว่าราวร้อยละ 7.67 คำนวณจาก $e^{0.0739}-1$ ค่าร้อยละนี้ไม่จำเป็นต้องเท่ากับความแตกต่างของค่าเฉลี่ยเลขคณิต ซึ่งขึ้นกับการแจกแจงของตัวคลาดเคลื่อนในแต่ละกลุ่มด้วย ค่าประมาณนี้แตกต่างจาก 0 อย่างมีนัยสำคัญที่ระดับร้อยละ 1 (t เท่ากับ 2.84) ส่วนโรคเรื้อรังที่เพิ่มขึ้น 1 โรคสัมพันธ์กับ `ldrugexp` ที่สูงขึ้น 0.4404 หน่วย หรือรายจ่ายที่สูงขึ้นราวร้อยละ 55 ผู้ที่มีผิวดำหรือเป็นฮิสแปนิกมีรายจ่ายต่ำกว่าราวร้อยละ 14 ขณะที่สัมประสิทธิ์ของรายได้ไม่แตกต่างจาก 0 อย่างมีนัยสำคัญที่ระดับร้อยละ 5 แบบจำลองอธิบายความผันแปรของ `ldrugexp` ได้ราวร้อยละ 18
#
# เครื่องหมายบวกของ `hi_empunion` ไม่สอดคล้องกับหน้าที่ของประกัน ซึ่งควรลดภาระที่ผู้ป่วยจ่ายเองเมื่อปริมาณการใช้ยาคงที่ ผลลัพธ์นี้จึงอาจสะท้อนการเลือกมีประกันของผู้ที่คาดว่าจะใช้ยามาก หรืออาจสะท้อนการใช้ยาที่เพิ่มขึ้นเมื่อมีประกัน OLS ไม่สามารถแยกกลไกทั้ง 2 ออกจากกันได้
#
# ### ข้อจำกัดและข้อผิดพลาดที่พบบ่อย
#
# นัยสำคัญทางสถิติของค่าประมาณ OLS ไม่ได้แสดงว่าประกันเป็นสาเหตุของรายจ่ายที่สูงขึ้น เนื่องจากการตีความเชิงสาเหตุต้องอาศัยข้อสมมติว่าการมีประกันไม่สัมพันธ์กับตัวคลาดเคลื่อน นอกจากนี้ robust standard error แก้ปัญหาความแปรปรวนไม่คงที่เท่านั้น แต่ไม่ได้แก้ความเอนเอียง (bias) ที่เกิดจากตัวแปรภายใน

# %% [markdown]
# ## 3. การประมาณค่า 2SLS ในแบบจำลองที่ระบุค่าได้พอดี
#
# ### แนวคิดและแบบจำลอง
#
# วิธี IV ใช้ความผันแปรของตัวแปรภายในเฉพาะส่วนที่เกิดจากตัวแปรเครื่องมือ $z$ ซึ่งไม่ปรากฏในสมการเชิงโครงสร้าง แบบจำลองที่ระบุค่าได้พอดี (just-identified) มีจำนวนตัวแปรเครื่องมือเท่ากับจำนวนตัวแปรภายใน ในหัวข้อนี้ใช้ `ssiratio` เป็นตัวแปรเครื่องมือเพียงตัวเดียว สมการขั้นที่ 1 (first stage) คือ
#
# $$ \mathit{hi\_empunion}_i = \pi_1\,\mathit{ssiratio}_i + \mathbf{x}_{2i}'\boldsymbol{\pi}_2 + v_i $$
#
# ตัวประมาณค่า 2SLS แทน `hi_empunion` ในสมการเชิงโครงสร้างด้วยค่าพยากรณ์จากขั้นที่ 1 รูปเมทริกซ์คือ
#
# $$ \hat{\boldsymbol\beta}_{2SLS} = \left[\mathbf{X}'\mathbf{Z}(\mathbf{Z}'\mathbf{Z})^{-1}\mathbf{Z}'\mathbf{X}\right]^{-1}\mathbf{X}'\mathbf{Z}(\mathbf{Z}'\mathbf{Z})^{-1}\mathbf{Z}'\mathbf{y} $$
#
# โดย $\mathbf{Z}$ รวมทั้งตัวแปรเครื่องมือและ $\mathbf{x}_2$ เมื่อมีตัวแปรเครื่องมือ 1 ตัว ค่าประมาณของ $\beta_1$ เท่ากับสัมประสิทธิ์ของ $z$ ในสมการรูปลดรูป (reduced form) ของ $y$ หารด้วยสัมประสิทธิ์ของ $z$ ในขั้นที่ 1
#
# $$ \hat\beta_{1,IV} = \hat\rho_1 / \hat\pi_1 $$
#
# ### ข้อสมมติ
#
# นอกจากข้อสมมติว่าตัวแปรควบคุมเป็นตัวแปรภายนอก (exogenous variable) แล้ว ตัวแปรเครื่องมือต้องเป็นไปตามข้อสมมติ 2 ข้อ ข้อแรกคือความเกี่ยวข้อง (relevance) หรือ $\pi_1 \neq 0$ ซึ่งทดสอบได้จากขั้นที่ 1 ข้อที่ 2 คือความสมเหตุสมผล (validity) หรือ $E(z_i u_i)=0$ ซึ่งหมายความว่า ตัวแปรเครื่องมือต้องไม่สัมพันธ์กับปัจจัยที่ไม่ได้สังเกต และต้องมีผลต่อรายจ่ายค่ายาผ่านการมีประกันเท่านั้น ข้อที่ 2 ทดสอบไม่ได้ในแบบจำลองที่ระบุค่าได้พอดี จึงต้องอาศัยเหตุผลทางเศรษฐศาสตร์
#
# หากผลของประกันแตกต่างกันระหว่างบุคคล การตีความเชิงสาเหตุต้องอาศัยข้อสมมติ 4 ข้อ ได้แก่ (1) เมื่อกำหนดตัวแปรควบคุมแล้ว ตัวแปรเครื่องมือเป็นอิสระจากผลลัพธ์ศักย์ (potential outcomes) และจากสถานะการมีประกันศักย์ (potential treatment status) (2) ตัวแปรเครื่องมือมีผลต่อรายจ่ายค่ายาผ่านการมีประกันเท่านั้น (exclusion restriction) (3) ความเกี่ยวข้อง และ (4) monotonicity กล่าวคือ ตัวแปรเครื่องมือไม่ทำให้บุคคลใดเปลี่ยนสถานะการมีประกันไปในทิศทางตรงข้ามกับบุคคลอื่น โดยบางคนอาจไม่เปลี่ยนสถานะ ในกรณีที่ตัวแปรเครื่องมือมี 2 ค่า ค่าประมาณ IV คือผลเฉลี่ยของกลุ่มที่เปลี่ยนสถานะการมีประกันตามตัวแปรเครื่องมือ (local average treatment effect: LATE) (Angrist & Pischke, 2009) ส่วน `ssiratio` เป็นตัวแปรต่อเนื่องและแบบจำลองมีตัวแปรควบคุม ค่าประมาณจึงอาจตีความได้เป็นค่าเฉลี่ยถ่วงน้ำหนักของผลเฉพาะกลุ่ม เมื่อข้อสมมติดังกล่าวเป็นจริงและแบบจำลองควบคุมตัวแปรร่วมในรูปแบบที่เหมาะสม
#
# ### คำสั่งใน Stata และ Python
#
# | Stata | Python |
# |---|---|
# | `ivregress 2sls ldrugexp (hi_empunion = ssiratio) $x2list, vce(robust)` | `IV2SLS(y, X2, D, dfe[["ssiratio"]]).fit(cov_type="robust")` |
# | ตัวเลือก `first` | `sm.OLS(dfe[endog_var], X_fs).fit(cov_type="HC1", use_t=True)` |
#
# คำสั่ง `IV2SLS` รับตัวแปรตาม ตัวแปรภายนอกซึ่งรวมค่าคงที่ ตัวแปรภายใน และตัวแปรเครื่องมือ ตามลำดับ `ivregress` และ `IV2SLS` ใช้ตัวหาร $n$ ในการคำนวณความแปรปรวนและใช้การแจกแจงปกติ จึงรายงานสถิติ z ส่วนขั้นที่ 1 ใช้ตัวหาร $n-k$ และรายงานสถิติ t
#
# ### ความหมายของค่าที่พิมพ์
#
# ตารางแรกคือขั้นที่ 1 สัมประสิทธิ์ของ `ssiratio` แสดงทิศทางและขนาดของความเกี่ยวข้อง ตารางที่ 2 คือสมการเชิงโครงสร้าง โดย Wald chi2(6) ทดสอบว่าสัมประสิทธิ์ความชันทั้ง 6 ตัวเท่ากับ 0 พร้อมกัน สถิตินี้มีการแจกแจงไคกำลังสอง จึงไม่ใช่สถิติ F

# %%
X_fs = pd.concat([dfe[["ssiratio"]], X2], axis=1)
first = sm.OLS(dfe[endog_var], X_fs).fit(cov_type="HC1", use_t=True)

print("First stage, dependent variable: hi_empunion")
print(reg_table(first).round(4).to_string())
slopes = first.f_test(np.eye(7)[[X_fs.columns.get_loc(v) for v in ["ssiratio"] + x2list]])
print(f"\nF({int(slopes.df_num)}, {int(slopes.df_denom)}) for all slopes = {float(np.squeeze(slopes.fvalue)):.2f}"
      f"   R-squared = {first.rsquared:.4f}   Adj. R-squared = {first.rsquared_adj:.4f}"
      f"   Root MSE = {np.sqrt(first.mse_resid):.4f}")

iv_just = IV2SLS(y, X2, D, dfe[["ssiratio"]]).fit(cov_type="robust")
print("\n2SLS with 1 instrument (ssiratio), dependent variable: ldrugexp")
print(iv_table(iv_just).round(4).to_string())
print(f"\nN = {n:,}   Wald chi2(6) = {iv_just.f_statistic.stat:.2f}   p = {iv_just.f_statistic.pval:.4f}"
      f"   R-squared = {iv_just.rsquared:.4f}   Root MSE = {np.sqrt(iv_just.s2):.4f}")
print(f"Implied change in out-of-pocket drug spending: {100 * (np.exp(iv_just.params[endog_var]) - 1):.2f}%")

# %%
# ค่าประมาณ IV จากอัตราส่วนของ reduced form ต่อ first stage
reduced = sm.OLS(y, X_fs).fit(cov_type="HC1", use_t=True)
print(f"Reduced-form coefficient of ssiratio: {reduced.params['ssiratio']:.4f}")
print(f"First-stage coefficient of ssiratio:  {first.params['ssiratio']:.4f}")
print(f"Ratio (IV estimate):                  {reduced.params['ssiratio'] / first.params['ssiratio']:.4f}")

# การประมาณขั้นที่ 2 ด้วย OLS โดยตรง ให้สัมประสิทธิ์เดียวกันแต่ standard error ไม่ถูกต้อง
X_second = X2.assign(hi_hat=first.fittedvalues)
second = sm.OLS(y, X_second).fit(cov_type="HC1", use_t=True)
print(f"\nManual second stage: coef = {second.params['hi_hat']:.4f}, OLS-reported SE = {second.bse['hi_hat']:.4f}")
print(f"IV2SLS:              coef = {iv_just.params[endog_var]:.4f}, correct SE      = {iv_just.std_errors[endog_var]:.4f}")

# %% [markdown]
# ### การตีความผลลัพธ์
#
# ผลขั้นที่ 1 ชี้ว่า `ssiratio` มีความสัมพันธ์เชิงลบกับการมีประกัน สัมประสิทธิ์เท่ากับ −0.1916 (t เท่ากับ −8.11) กล่าวคือ เมื่อสัดส่วนรายได้จากระบบประกันสังคมสูงขึ้น 0.10 ความน่าจะเป็นที่จะมีประกันจากนายจ้างหรือสหภาพแรงงานลดลงราว 1.9 จุดร้อยละ (percentage points) ทิศทางนี้สอดคล้องกับเหตุผลว่า ผู้ที่พึ่งพารายได้จากระบบประกันสังคมเป็นหลักมักมีประวัติการทำงานที่ให้สวัสดิการน้อยกว่า
#
# ผลลัพธ์ชุดถัดมาแสดงที่มาของค่าประมาณ IV สัมประสิทธิ์ของ `ssiratio` ในสมการรูปลดรูปเท่ากับ 0.1720 กล่าวคือ สัดส่วนรายได้จากระบบประกันสังคมที่สูงขึ้นสัมพันธ์กับรายจ่ายค่ายาที่สูงขึ้น ส่วนสัมประสิทธิ์ในขั้นที่ 1 เท่ากับ −0.1916 หาก `ssiratio` เป็นไปตามข้อสมมติทั้ง 4 ข้อข้างต้น ได้แก่ ความเป็นอิสระเมื่อกำหนดตัวแปรควบคุมแล้ว exclusion restriction ความเกี่ยวข้อง และ monotonicity อีกทั้งแบบจำลองควบคุมตัวแปรร่วมในรูปแบบที่เหมาะสม รายจ่ายที่สูงขึ้นนี้ตีความได้ว่าเกิดจากความน่าจะเป็นที่จะมีประกันซึ่งลดลง อัตราส่วนของสัมประสิทธิ์ทั้ง 2 เท่ากับ −0.8976 ซึ่งตรงกับค่าประมาณ 2SLS
#
# ค่าประมาณ 2SLS ของ `hi_empunion` เท่ากับ −0.8976 โดยมี robust standard error 0.2211 และแตกต่างจาก 0 อย่างมีนัยสำคัญที่ระดับร้อยละ 1 ภายใต้ข้อสมมติว่า `ssiratio` เป็นตัวแปรเครื่องมือที่สมเหตุสมผล และผลของประกันต่อลอการิทึมของรายจ่ายเท่ากันทุกคน ประกันเสริมลดรายจ่ายค่ายาที่ผู้ป่วยจ่ายเองลงราวร้อยละ 59 ช่วงความเชื่อมั่นร้อยละ 95 ของสัมประสิทธิ์อยู่ระหว่าง −1.3310 ถึง −0.4642 จึงมีความไม่แน่นอนค่อนข้างมาก ทั้งนี้ standard error ของ 2SLS คิดเป็นราว 8.5 เท่าของ OLS เนื่องจาก 2SLS ใช้ความผันแปรของการมีประกันเฉพาะส่วนน้อยที่มาจากตัวแปรเครื่องมือ
#
# ค่าประมาณ IV ต่ำกว่าค่าประมาณ OLS (0.0739) และมีเครื่องหมายตรงข้าม ความแตกต่างนี้สอดคล้องกับคำอธิบายว่า ผู้ที่คาดว่าจะมีรายจ่ายสูงมีแนวโน้มเลือกมีประกัน อย่างไรก็ตาม การเปรียบเทียบค่าประมาณเพียงอย่างเดียวไม่เพียงพอที่จะสรุปทิศทางความเอนเอียงของ OLS เนื่องจากความแตกต่างอาจเกิดจากตัวแปรเครื่องมือที่ไม่สมเหตุสมผล หรือเกิดจาก LATE ของกลุ่มที่ตอบสนองต่อตัวแปรเครื่องมือซึ่งต่างจากผลเฉลี่ยของประชากรก็ได้
#
# ### ข้อจำกัดและข้อผิดพลาดที่พบบ่อย
#
# ข้อผิดพลาดที่พบบ่อยคือการประมาณ 2 ขั้นด้วย OLS แยกกัน แล้วใช้ standard error ของขั้นที่ 2 โดยตรง วิธีดังกล่าวให้สัมประสิทธิ์ถูกต้อง แต่คำนวณเศษเหลือ (residual) จากค่าพยากรณ์ของ `hi_empunion` แทนค่าจริง ในข้อมูลชุดนี้ standard error จากวิธีดังกล่าวเท่ากับ 0.1909 ซึ่งต่ำกว่าค่าที่ถูกต้อง 0.2211 ส่วน R-squared ของ 2SLS ไม่ใช่เกณฑ์เลือกแบบจำลอง เนื่องจากตัวประมาณค่า IV ไม่ได้ทำให้ผลรวมกำลังสองของเศษเหลือต่ำที่สุด ค่านี้อาจติดลบได้
#
# ความสมเหตุสมผลของ `ssiratio` เป็นประเด็นที่ควรพิจารณาอย่างระมัดระวัง ตัวอย่างเช่น สัดส่วนรายได้จากระบบประกันสังคมอาจสัมพันธ์กับสุขภาพหรือฐานะที่ตัวแปรควบคุมวัดได้ไม่ครบ ซึ่งมีผลต่อรายจ่ายค่ายาโดยตรง

# %% [markdown]
# ## 4. แบบจำลองที่มีเงื่อนไขส่วนเกินและตัวประมาณค่า GMM
#
# ### แนวคิดและแบบจำลอง
#
# แบบจำลองมีเงื่อนไขส่วนเกิน (over-identified) เมื่อจำนวนตัวแปรเครื่องมือมากกว่าจำนวนตัวแปรภายใน หัวข้อนี้ใช้ `ssiratio` และ `multlc` ร่วมกัน เงื่อนไขโมเมนต์ (moment conditions) คือ $E[\mathbf{z}_i(y_i-\mathbf{x}_i'\boldsymbol\beta)]=\mathbf{0}$ โดย $\mathbf{z}_i$ รวมตัวแปรเครื่องมือ 2 ตัว ตัวแปรควบคุม 5 ตัว และค่าคงที่ จึงมีเงื่อนไข 8 ข้อสำหรับพารามิเตอร์ 7 ตัว โดยทั่วไปจึงไม่มีค่า $\boldsymbol\beta$ ที่ทำให้โมเมนต์ของตัวอย่างเท่ากับ 0 ทุกข้อ ตัวประมาณค่า GMM เลือกค่าที่ทำให้ผลรวมกำลังสองถ่วงน้ำหนักของโมเมนต์ต่ำที่สุด
#
# $$ \hat{\boldsymbol\beta}_{GMM} = \arg\min_{\boldsymbol\beta}\; \mathbf{g}(\boldsymbol\beta)'\,\mathbf{W}\,\mathbf{g}(\boldsymbol\beta), \qquad \mathbf{g}(\boldsymbol\beta)=\frac{1}{n}\sum_{i=1}^{n}\mathbf{z}_i(y_i-\mathbf{x}_i'\boldsymbol\beta) $$
#
# ตัวประมาณค่า 2SLS คือ GMM ที่ใช้ $\mathbf{W}$ เป็นสัดส่วนกับ $(\mathbf{Z}'\mathbf{Z})^{-1}$ ส่วน GMM ที่มีประสิทธิภาพ (efficient GMM) ใช้ $\mathbf{W}=\hat{\mathbf{S}}^{-1}$ โดย $\hat{\mathbf S}=n^{-1}\sum_i \hat u_i^2\,\mathbf{z}_i\mathbf{z}_i'$ คำนวณจากเศษเหลือของขั้นก่อนหน้า
#
# ### ข้อสมมติ
#
# ตัวแปรเครื่องมือทุกตัวต้องสมเหตุสมผล และชุดตัวแปรเครื่องมือต้องเกี่ยวข้องกับตัวแปรภายใน ภายใต้ข้อสมมตินี้ ทั้ง 2SLS และ GMM มีความสอดคล้องไม่ว่าจะเลือกเมทริกซ์น้ำหนักแบบใด เมทริกซ์น้ำหนักมีผลต่อประสิทธิภาพ กล่าวคือ 2SLS มีประสิทธิภาพเมื่อความแปรปรวนของตัวคลาดเคลื่อนคงที่ ส่วน GMM ที่ใช้น้ำหนักแบบ robust มีประสิทธิภาพเชิงเส้นกำกับ (asymptotically efficient) เมื่อความแปรปรวนไม่คงที่ และน้ำหนักแบบ cluster ยอมให้ตัวคลาดเคลื่อนภายในกลุ่มเดียวกันสัมพันธ์กัน
#
# ### คำสั่งใน Stata และ Python
#
# | ชื่อในตาราง | Stata | Python |
# |---|---|---|
# | `TwoSLSJust` | `ivregress 2sls ldrugexp (hi_empunion = ssiratio) $x2list, vce(robust)` | `IV2SLS(...).fit(cov_type="robust")` |
# | `TwoSLS` | `ivregress 2sls $ivmodel, vce(robust)` | `IV2SLS(...).fit(cov_type="robust")` |
# | `GMM_het` | `ivregress gmm $ivmodel, wmatrix(robust)` | `IVGMM(..., weight_type="robust").fit(cov_type="robust")` |
# | `GMM_igmm` | ตัวเลือก `igmm` | `.fit(iter_limit=100, cov_type="robust")` |
# | `GMM_clu` | `wmatrix(cluster age)` | `IVGMM(..., weight_type="clustered", clusters=age_cluster).fit(cov_type="clustered", clusters=age_cluster)` |
# | `TwoSLS_def` | `ivregress 2sls $ivmodel` | `.fit(cov_type="unadjusted")` |
#
# ### ความหมายของค่าที่พิมพ์
#
# แต่ละคอลัมน์คือตัวประมาณค่า 1 แบบ แถวบนของตัวแปรแต่ละตัวคือสัมประสิทธิ์ และแถวล่างในวงเล็บคือ standard error การเปรียบเทียบ `TwoSLS` กับ `TwoSLS_def` แสดงผลของวิธีคำนวณความแปรปรวน เนื่องจากสัมประสิทธิ์เท่ากันทุกตัว

# %%
Z2 = dfe[["ssiratio", "multlc"]]
age_cluster = dfe["age"].astype(int).to_numpy()

iv_over = IV2SLS(y, X2, D, Z2).fit(cov_type="robust")
iv_def = IV2SLS(y, X2, D, Z2).fit(cov_type="unadjusted")
gmm_het = IVGMM(y, X2, D, Z2, weight_type="robust").fit(cov_type="robust")
gmm_igmm = IVGMM(y, X2, D, Z2, weight_type="robust").fit(iter_limit=100, cov_type="robust")
gmm_clu = IVGMM(y, X2, D, Z2, weight_type="clustered", clusters=age_cluster).fit(
    cov_type="clustered", clusters=age_cluster)

table4 = {"TwoSLSJust": iv_just, "TwoSLS": iv_over, "GMM_het": gmm_het,
          "GMM_igmm": gmm_igmm, "GMM_clu": gmm_clu, "TwoSLS_def": iv_def}
print("Instruments: ssiratio (TwoSLSJust); ssiratio and multlc (other columns)")
print(estimates_table({k: (m.params, m.std_errors) for k, m in table4.items()}, digits=5))
print("Standard errors in parentheses")
print(f"\nNumber of age clusters: {len(np.unique(age_cluster))}")

# %% [markdown]
# ### การตีความผลลัพธ์
#
# การเพิ่ม `multlc` เป็นตัวแปรเครื่องมือตัวที่ 2 เปลี่ยนค่าประมาณ 2SLS ของ `hi_empunion` จาก −0.89759 เป็น −0.98993 และลด standard error จาก 0.22113 เหลือ 0.20459 ตัวประมาณค่า GMM แบบ 2 ขั้นและแบบทำซ้ำ (iterated GMM) ให้ค่า −0.99328 และ −0.99329 ซึ่งใกล้เคียงกับ 2SLS มาก การปรับน้ำหนักตามความแปรปรวนไม่คงที่จึงมีผลต่อค่าประมาณและ standard error เพียงเล็กน้อยในข้อมูลชุดนี้ เมื่อเปรียบเทียบ `TwoSLS` กับ `TwoSLS_def` สัมประสิทธิ์เท่ากันทุกตัว แต่ standard error แบบ robust ของ `hi_empunion` (0.20459) สูงกว่าแบบที่สมมติให้ความแปรปรวนคงที่ (0.19221) ราวร้อยละ 6
#
# น้ำหนักแบบ cluster ตามอายุให้ค่าประมาณ −1.03587 ซึ่งต่างจากคอลัมน์อื่นเล็กน้อย ขณะที่ standard error ของ `age` เพิ่มจาก 0.00290 เป็น 0.00626 ซึ่งอาจเกิดจากตัวคลาดเคลื่อนของผู้ที่มีอายุเท่ากันสัมพันธ์กัน ในขณะที่ `age` มีค่าเดียวกันสำหรับทุกคนในกลุ่ม ค่าประมาณทั้ง 6 คอลัมน์มีเครื่องหมายลบและมีนัยสำคัญที่ระดับร้อยละ 1 ข้อสรุปเชิงทิศทางจึงไม่ขึ้นกับการเลือกตัวประมาณค่าภายใต้ตัวแปรเครื่องมือ 2 ตัวนี้
#
# ### ข้อจำกัดและข้อผิดพลาดที่พบบ่อย
#
# ความใกล้เคียงกันของ 2SLS และ GMM ไม่ได้แสดงว่าตัวแปรเครื่องมือสมเหตุสมผล เนื่องจากทั้ง 2 วิธีใช้เงื่อนไขโมเมนต์ชุดเดียวกัน นอกจากนี้ ทฤษฎีของความแปรปรวนแบบ cluster อาศัยจำนวนกลุ่มที่มาก ข้อมูลชุดนี้มีเพียง 27 กลุ่มอายุ standard error ในคอลัมน์ `GMM_clu` จึงควรใช้อย่างระมัดระวัง ส่วนการเพิ่มตัวแปรเครื่องมือจำนวนมากอาจเพิ่มความเอนเอียงในตัวอย่างจำกัดของ 2SLS โดยเฉพาะเมื่อตัวแปรที่เพิ่มมีความเกี่ยวข้องต่ำ

# %% [markdown]
# ### สถิติขั้นที่ 1 การทดสอบความเป็นตัวแปรภายใน และ LIML เมื่อใช้ตัวแปรเครื่องมือ 2 ตัว
#
# เซลล์ถัดไปคำนวณสถิติ 3 ค่าจากแบบจำลองที่ใช้ `ssiratio` และ `multlc` ซึ่งหัวข้อที่ 5, 8 และ 10 อธิบายแนวคิดโดยละเอียด ค่าแรกคือสถิติ F แบบ robust ของตัวแปรเครื่องมือทั้ง 2 ตัวในขั้นที่ 1 (`estat firststage`) เท่ากับ 58.6119 ค่าที่ 2 คือสถิติ F แบบ robust ของการทดสอบ Durbin-Wu-Hausman (`estat endogenous`) เท่ากับ 37.0514 จึงปฏิเสธสมมติฐานว่า `hi_empunion` เป็นตัวแปรภายนอกที่ระดับนัยสำคัญร้อยละ 1 ภายใต้ข้อสมมติว่าตัวแปรเครื่องมือทั้ง 2 ตัวสมเหตุสมผล ค่าที่ 3 คือค่าประมาณ LIML (`ivregress liml`) ของ `hi_empunion` เท่ากับ −0.99567 โดยมี robust standard error 0.20588 ค่านี้ใกล้เคียงกับ −0.98993 ของ 2SLS และ −0.99328 ของ GMM

# %%
first_2 = sm.OLS(dfe[endog_var], pd.concat([Z2, X2], axis=1)).fit(cov_type="HC1", use_t=True)
f_2 = first_2.f_test(np.eye(8)[:2])                 # สัมประสิทธิ์ของ ssiratio และ multlc เท่ากับ 0 พร้อมกัน
aug_2 = sm.OLS(y, pd.concat([X_ols, first_2.resid.rename("v1hat")], axis=1)).fit(cov_type="HC1", use_t=True)
dwh_2 = aug_2.f_test(np.eye(8)[[7]])                # สัมประสิทธิ์ของเศษเหลือจากขั้นที่ 1 เท่ากับ 0
liml_2 = IVLIML(y, X2, D, Z2).fit(cov_type="robust")

print("Model with 2 instruments (ssiratio, multlc)")
for label, test in [("First-stage robust F", f_2), ("Durbin-Wu-Hausman robust F", dwh_2)]:
    print(f"{label:<27} F({int(test.df_num)}, {int(test.df_denom)}) = {float(np.squeeze(test.fvalue)):.4f}   p = {float(test.pvalue):.4f}")
print(f"LIML coefficient of hi_empunion = {liml_2.params[endog_var]:.5f}   robust SE = {liml_2.std_errors[endog_var]:.5f}")

# %% [markdown]
# ## 5. การทดสอบความเป็นตัวแปรภายใน
#
# ### แนวคิดและแบบจำลอง
#
# การทดสอบ Durbin-Wu-Hausman (DWH) พิจารณาว่าข้อมูลขัดแย้งกับสมมติฐานที่ว่า `hi_empunion` เป็นตัวแปรภายนอก (exogenous) หรือไม่ หากไม่มีปัญหาตัวแปรภายใน OLS จะมีความสอดคล้องและโดยทั่วไปมีความแปรปรวนต่ำกว่า IV การทดสอบแบบการถดถอยเพิ่มเศษเหลือจากขั้นที่ 1 ลงในสมการเชิงโครงสร้าง
#
# $$ \mathit{ldrugexp}_i = \beta_1\,\mathit{hi\_empunion}_i + \mathbf{x}_{2i}'\boldsymbol\beta_2 + \delta\,\hat v_i + \varepsilon_i, \qquad H_0:\ \delta = 0 $$
#
# เศษเหลือ $\hat v_i$ คือส่วนของการมีประกันที่ตัวแปรเครื่องมือและตัวแปรควบคุมอธิบายไม่ได้ หาก $\hat v_i$ มีความสัมพันธ์กับรายจ่ายหลังควบคุม `hi_empunion` แล้ว แสดงว่าส่วนนี้สัมพันธ์กับตัวคลาดเคลื่อนของสมการเชิงโครงสร้าง
#
# ### ข้อสมมติ
#
# การทดสอบนี้ใช้ค่าประมาณ IV เป็นเกณฑ์เปรียบเทียบ จึงต้องสมมติว่าตัวแปรเครื่องมือสมเหตุสมผลและเกี่ยวข้องเพียงพอ การใช้เมทริกซ์ความแปรปรวนแบบ robust ทำให้การทดสอบใช้ได้เมื่อความแปรปรวนไม่คงที่
#
# ### คำสั่งใน Stata และ Python
#
# | Stata | Python |
# |---|---|
# | `estat endogenous` บรรทัด Robust score chi2 | `iv_just.wooldridge_score` |
# | `estat endogenous` บรรทัด Robust regression F | การทดสอบ F ของ `v1hat` ในการถดถอยที่ใช้ `HC1` |
# | `predict v1hat, resid` แล้ว `test v1hat` | `sm.OLS(...).fit(cov_type="HC1", use_t=True).f_test(...)` |
#
# ### ความหมายของค่าที่พิมพ์
#
# สถิติ score มีการแจกแจงไคกำลังสอง 1 องศาอิสระภายใต้ $H_0$ ส่วนสถิติจากการถดถอยมีการแจกแจง F ที่ 1 และ 10,081 องศาอิสระ ค่า p-value ต่ำแสดงว่าข้อมูลขัดแย้งกับ $H_0$

# %%
v1hat = first.resid.rename("v1hat")
aug = sm.OLS(y, pd.concat([X_ols, v1hat], axis=1)).fit(cov_type="HC1", use_t=True)
dwh = aug.f_test(np.eye(8)[[7]])
score = iv_just.wooldridge_score

print("H0: hi_empunion is exogenous (instrument: ssiratio)")
print(f"Coefficient of v1hat = {aug.params['v1hat']:.4f}, robust SE = {aug.bse['v1hat']:.4f}, t = {aug.tvalues['v1hat']:.4f}")
print(f"Robust regression F(1, {int(dwh.df_denom)}) = {float(np.squeeze(dwh.fvalue)):.4f}   p = {float(dwh.pvalue):.4f}")
print(f"Robust score chi2(1)          = {score.stat:.4f}   p = {score.pval:.4f}")
print(f"Coefficient of hi_empunion in the augmented regression = {aug.params[endog_var]:.4f}")

# %% [markdown]
# ### การตีความผลลัพธ์
#
# สถิติ F เท่ากับ 26.4333 และสถิติ score เท่ากับ 24.9350 โดยมี p-value ต่ำกว่า 0.0001 ทั้ง 2 กรณี จึงปฏิเสธสมมติฐานว่า `hi_empunion` เป็นตัวแปรภายนอกที่ระดับนัยสำคัญร้อยละ 1 ผลนี้สนับสนุนการใช้ IV แทน OLS ภายใต้เงื่อนไขว่า `ssiratio` สมเหตุสมผล สัมประสิทธิ์ของ `hi_empunion` ในการถดถอยที่เพิ่ม $\hat v_i$ เท่ากับ −0.8976 ซึ่งเท่ากับค่าประมาณ 2SLS เนื่องจากการเพิ่ม $\hat v_i$ เป็นวิธี control function ที่ให้ค่าประมาณเดียวกันในแบบจำลองเชิงเส้น
#
# สัมประสิทธิ์ของ $\hat v_i$ เท่ากับ 0.9892 ค่าบวกแสดงว่า ส่วนของการมีประกันที่ตัวแปรเครื่องมืออธิบายไม่ได้สัมพันธ์กับรายจ่ายที่สูงขึ้น ซึ่งสอดคล้องกับการเลือกมีประกันของผู้ที่คาดว่าจะใช้ยามาก
#
# ### ข้อจำกัดและข้อผิดพลาดที่พบบ่อย
#
# การปฏิเสธ $H_0$ อาจเกิดจากตัวแปรเครื่องมือที่ไม่สมเหตุสมผล เนื่องจากการทดสอบวัดความแตกต่างระหว่าง OLS กับ IV โดยไม่สามารถระบุว่าตัวประมาณค่าใดผิด ในทางกลับกัน การไม่ปฏิเสธ $H_0$ ไม่ได้พิสูจน์ว่าตัวแปรเป็นตัวแปรภายนอก เนื่องจากการทดสอบมีกำลัง (power) ต่ำเมื่อตัวแปรเครื่องมืออ่อน ทั้งนี้ standard error ของสัมประสิทธิ์อื่นในการถดถอยที่เพิ่ม $\hat v_i$ ยังไม่รวมความไม่แน่นอนจากการประมาณขั้นที่ 1 จึงไม่ควรใช้แทน standard error ของ 2SLS

# %% [markdown]
# ## 6. การทดสอบเงื่อนไขส่วนเกิน
#
# ### แนวคิดและแบบจำลอง
#
# แบบจำลองที่มีตัวแปรเครื่องมือมากกว่าตัวแปรภายในสามารถทดสอบได้ว่า เงื่อนไขโมเมนต์ทุกข้อเป็นจริงพร้อมกันหรือไม่ สถิติ J ของ Hansen คือค่าต่ำสุดของฟังก์ชันวัตถุประสงค์ของ GMM คูณด้วยขนาดตัวอย่าง
#
# $$ J = n\,\mathbf{g}(\hat{\boldsymbol\beta})'\,\hat{\mathbf S}^{-1}\,\mathbf{g}(\hat{\boldsymbol\beta}) \;\overset{a}{\sim}\; \chi^2(m-r) $$
#
# โดย $\mathbf{g}(\hat{\boldsymbol\beta})$ คือค่าเฉลี่ยของโมเมนต์ในตัวอย่าง $m$ คือจำนวนตัวแปรเครื่องมือที่ไม่อยู่ในสมการเชิงโครงสร้าง และ $r$ คือจำนวนตัวแปรภายใน สมมติฐานหลักคือ $H_0: E(\mathbf{z}_i u_i)=\mathbf{0}$ สำหรับเงื่อนไขทุกข้อพร้อมกัน สถิติ J มีการแจกแจงไคกำลังสองที่ $m-r$ องศาอิสระเมื่อ $H_0$ เป็นจริงและขนาดตัวอย่างใหญ่
#
# ### ข้อสมมติ
#
# การทดสอบต้องมีตัวแปรเครื่องมือที่สมเหตุสมผลอย่างน้อยเท่ากับจำนวนตัวแปรภายใน เพื่อให้ระบุค่าพารามิเตอร์ได้ การทดสอบนี้จึงตรวจความสอดคล้องระหว่างตัวแปรเครื่องมือด้วยกัน มิใช่ทดสอบความสมเหตุสมผลของแต่ละตัวโดยตรง นอกจากนี้ยังสมมติว่าผลของประกันเท่ากันทุกคน หากผลแตกต่างกัน ตัวแปรเครื่องมือที่สมเหตุสมผลทุกตัวอาจให้ค่าประมาณต่างกันได้
#
# ### คำสั่งใน Stata และ Python
#
# | Stata | Python |
# |---|---|
# | `ivregress gmm ..., wmatrix(robust)` แล้ว `estat overid` | `IVGMM(...).fit(...).j_stat` |
#
# ### ความหมายของค่าที่พิมพ์
#
# ตารางแรกคือผลการประมาณค่า GMM ที่ใช้ตัวแปรเครื่องมือครบ 4 ตัว ซึ่งอ่านเช่นเดียวกับตารางในหัวข้อที่ 3 ส่วน 2 บรรทัดสุดท้ายรายงานการทดสอบ Hansen J โดย J from formula คือค่าที่คำนวณจากสูตรข้างต้นโดยตรง
#
# J คือค่าสถิติที่คูณด้วย $n$ แล้ว df คือจำนวนเงื่อนไขส่วนเกิน และ p คือความน่าจะเป็นที่จะได้ค่า J อย่างน้อยเท่ากับค่าที่คำนวณได้หาก $H_0$ เป็นจริง

# %%
gmm_all = IVGMM(y, X2, D, dfe[z_all], weight_type="robust").fit(cov_type="robust")

print("GMM with 4 instruments (ssiratio, lowincome, multlc, firmsz), dependent variable: ldrugexp")
print(iv_table(gmm_all).round(4).to_string())
print(f"\nWald chi2(6) = {gmm_all.f_statistic.stat:.2f}   R-squared = {gmm_all.rsquared:.4f}"
      f"   Root MSE = {np.sqrt(gmm_all.s2):.4f}")


def hansen_j(z_names, beta):
    """คำนวณ J จากสูตร โดยใช้เศษเหลือของ 2SLS ในเมทริกซ์ S"""
    Z = np.column_stack([X2, dfe[z_names]])
    X = np.column_stack([X2, D])
    b_2sls = IV2SLS(y, X2, D, dfe[z_names]).fit().params.to_numpy()
    u_2sls = y.to_numpy() - X @ b_2sls
    S = (Z.T * u_2sls**2) @ Z / n
    g = Z.T @ (y.to_numpy() - X @ beta.to_numpy()) / n
    return n * g @ np.linalg.solve(S, g)


print("\nTest of over-identifying restrictions (Hansen J), H0: all moment conditions hold")
for label, names, res in [("2 instruments: ssiratio, multlc", ["ssiratio", "multlc"], gmm_het),
                          ("4 instruments: all", z_all, gmm_all)]:
    j = res.j_stat
    print(f"{label:<32} J = {j.stat:8.4f}   df = {j.df}   p = {j.pval:.4f}   J from formula = {hansen_j(names, res.params):.4f}")

# %% [markdown]
# ### การตีความผลลัพธ์
#
# เมื่อใช้ `ssiratio` และ `multlc` สถิติ J เท่ากับ 1.0475 และ p-value เท่ากับ 0.3061 จึงไม่ปฏิเสธสมมติฐานว่าเงื่อนไขโมเมนต์ทุกข้อเป็นจริงพร้อมกัน ผลนี้มีความหมายเพียงว่า ตัวแปรเครื่องมือทั้ง 2 ให้ค่าประมาณที่ไม่ต่างกันเกินกว่าความคลาดเคลื่อนจากการสุ่ม การไม่ปฏิเสธไม่ใช่หลักฐานว่าตัวแปรเครื่องมือสมเหตุสมผล เนื่องจากหากตัวแปรเครื่องมือทั้ง 2 ตัวทำให้ค่าประมาณเอนเอียงในทิศทางและขนาดใกล้เคียงกัน การทดสอบก็อาจไม่ปฏิเสธได้เช่นกัน
#
# เมื่อใช้ตัวแปรเครื่องมือครบ 4 ตัว สถิติ J เท่ากับ 11.5903 ที่ 3 องศาอิสระ และ p-value เท่ากับ 0.0089 จึงปฏิเสธสมมติฐานหลักที่ระดับนัยสำคัญร้อยละ 1 กล่าวคือ เงื่อนไขโมเมนต์ไม่ได้เป็นจริงพร้อมกันทุกข้อ ตัวแปรเครื่องมืออย่างน้อย 1 ตัวจึงอาจไม่สมเหตุสมผล หรือผลของประกันอาจแตกต่างกันระหว่างกลุ่มที่ตอบสนองต่อตัวแปรเครื่องมือแต่ละตัว ค่าประมาณ −0.8124 จาก GMM ที่ใช้ตัวแปรเครื่องมือ 4 ตัวจึงควรตีความอย่างระมัดระวัง
#
# ### ข้อจำกัดและข้อผิดพลาดที่พบบ่อย
#
# ข้อผิดพลาดที่พบบ่อยที่สุดคือการสรุปว่าตัวแปรเครื่องมือสมเหตุสมผลเมื่อไม่ปฏิเสธ $H_0$ อีกข้อหนึ่งคือการนำค่าของฟังก์ชันวัตถุประสงค์ $\mathbf{g}'\hat{\mathbf S}^{-1}\mathbf{g}$ ไปเทียบกับการแจกแจงไคกำลังสองโดยไม่คูณด้วย $n$ ทั้งนี้ เมื่อปฏิเสธ $H_0$ การทดสอบไม่ได้ระบุว่าตัวแปรเครื่องมือตัวใดเป็นปัญหา ผู้วิเคราะห์จึงต้องพิจารณาเหตุผลทางเศรษฐศาสตร์ประกอบ และไม่ควรตัดตัวแปรเครื่องมือออกทีละตัวจนกว่าจะไม่ปฏิเสธ

# %% [markdown]
# ## 7. แบบจำลองที่ตัวแปรภายในเป็นตัวแปรหุ่น
#
# ### แนวคิดและแบบจำลอง
#
# ตัวแปรภายใน `hi_empunion` มีค่าเพียง 0 หรือ 1 แบบจำลอง treatment effects ใช้ลักษณะนี้โดยกำหนดให้การมีประกันเป็นไปตามสมการการเลือก (selection equation) แบบ probit
#
# $$ y_i = \beta_1 D_i + \mathbf{x}_{2i}'\boldsymbol\beta_2 + u_i, \qquad D_i = \mathbf{1}\left(\pi_1 z_i + \mathbf{x}_{2i}'\boldsymbol\pi_2 + v_i > 0\right) $$
#
# โดย $(u_i, v_i)$ มีการแจกแจงปกติร่วม มีส่วนเบี่ยงเบนมาตรฐาน $\sigma$ และ 1 และมีสหสัมพันธ์ $\rho$ เมื่อกำหนด $e_i = u_i/\sigma$, $a_i = \pi_1 z_i + \mathbf{x}_{2i}'\boldsymbol\pi_2$ และ $q_i = 2D_i - 1$ ฟังก์ชัน log likelihood ของหน่วยสังเกต $i$ คือ
#
# $$ \ell_i = \ln\Phi\!\left(q_i\,\frac{a_i+\rho e_i}{\sqrt{1-\rho^2}}\right) + \ln\phi(e_i) - \ln\sigma $$
#
# ค่า $\rho \neq 0$ หมายความว่า ปัจจัยที่ไม่ได้สังเกตซึ่งกำหนดการมีประกันสัมพันธ์กับปัจจัยที่ไม่ได้สังเกตซึ่งกำหนดรายจ่าย
#
# ### ข้อสมมติ
#
# นอกจากความสมเหตุสมผลของ `ssiratio` แล้ว วิธีความควรจะเป็นสูงสุด (maximum likelihood) ต้องสมมติว่าตัวคลาดเคลื่อนมีการแจกแจงปกติร่วมและมีความแปรปรวนคงที่ ข้อสมมติเพิ่มเติมนี้ทำให้ได้ค่าประมาณที่แม่นยำขึ้นเมื่อเป็นจริง แต่อาจทำให้ตัวประมาณค่าไม่สอดคล้องเมื่อไม่เป็นจริง ในขณะที่ 2SLS ไม่ต้องใช้ข้อสมมตินี้
#
# ### คำสั่งใน Stata และ Python
#
# | Stata | Python |
# |---|---|
# | `treatreg ldrugexp $x2list, treat(hi_empunion = ssiratio $x2list)` | หาค่าสูงสุดของ log likelihood ด้วย `scipy.optimize.minimize` |
#
# การหาค่าสูงสุดใช้พารามิเตอร์ $\text{athrho}=\tanh^{-1}\rho$ และ $\text{lnsigma}=\ln\sigma$ เช่นเดียวกับ Stata เพื่อให้ $\rho$ อยู่ระหว่าง −1 ถึง 1 และ $\sigma$ เป็นบวกเสมอ standard error คำนวณจากเมทริกซ์ผกผันของ Hessian ของค่าลบ log likelihood ทั้งนี้ ค่า Wald chi2(6) ที่คำนวณได้เท่ากับ 1931.56 ส่วนผลลัพธ์ของ Stata ในสไลด์บรรยาย (ไฟล์ PDF) หน้า 13 เท่ากับ 1931.55 ค่าทั้ง 2 ต่างกันเฉพาะทศนิยมตำแหน่งสุดท้าย
#
# ### ความหมายของค่าที่พิมพ์
#
# ส่วนแรกคือสมการรายจ่าย ส่วนที่ 2 คือสมการ probit ของการมีประกัน ซึ่งสัมประสิทธิ์ไม่ใช่ผลต่อความน่าจะเป็นโดยตรง ค่า lambda คือ $\rho\sigma$ โดย standard error ของ rho, sigma และ lambda คำนวณด้วย delta method และการทดสอบ LR เปรียบเทียบแบบจำลองนี้กับแบบจำลองที่กำหนด $\rho=0$

# %%
Xo = X2.assign(hi_empunion=dfe[endog_var])          # สมการรายจ่าย
Xs = X2.assign(ssiratio=dfe["ssiratio"])            # สมการการเลือก
Xo_m, Xs_m, y_v, q_v = Xo.to_numpy(), Xs.to_numpy(), y.to_numpy(), 2 * dfe[endog_var].to_numpy() - 1
ko, ks = Xo_m.shape[1], Xs_m.shape[1]


def neg_loglik(theta):
    """คืนค่าลบของ log likelihood และ gradient"""
    b, g, rho, sigma = theta[:ko], theta[ko:ko + ks], np.tanh(theta[-2]), np.exp(theta[-1])
    e = (y_v - Xo_m @ b) / sigma
    a, r = Xs_m @ g, np.sqrt(1 - rho**2)
    k = q_v * (a + rho * e) / r
    mills = q_v * np.exp(stats.norm.logpdf(k) - stats.norm.logcdf(k))
    ll = stats.norm.logcdf(k) + stats.norm.logpdf(e) - np.log(sigma)
    grad = np.concatenate([Xo_m.T @ (e - mills * rho / r) / sigma, Xs_m.T @ mills / r,
                           [(mills * (e + rho * a) / r).sum(), (e**2 - 1 - mills * rho * e / r).sum()]])
    return -ll.sum(), -grad


def hessian(theta, h=1e-5):
    """เมทริกซ์ Hessian จากผลต่างกลางของ gradient"""
    m = len(theta)
    H = np.array([(neg_loglik(theta + h * row)[1] - neg_loglik(theta - h * row)[1]) / (2 * h) for row in np.eye(m)])
    return (H + H.T) / 2


ols0 = sm.OLS(y, Xo).fit()
probit0 = sm.Probit(dfe[endog_var], Xs).fit(disp=0)
start = np.concatenate([ols0.params, probit0.params, [0.0, 0.5 * np.log(ols0.ssr / n)]])
opt = optimize.minimize(neg_loglik, start, jac=True, hess=hessian, method="trust-exact", options={"gtol": 1e-4})
V_ml = np.linalg.inv(hessian(opt.x))
names = [("ldrugexp", v) for v in Xo.columns] + [("hi_empunion", v) for v in Xs.columns] + [("", "/athrho"), ("", "/lnsigma")]
ml = pd.DataFrame({"Coef.": opt.x, "Std. Err.": np.sqrt(np.diag(V_ml))},
                  index=pd.MultiIndex.from_tuples(names, names=["Equation", "Variable"]))
ml["z"] = ml["Coef."] / ml["Std. Err."]
ml["P>|z|"] = 2 * stats.norm.sf(ml["z"].abs())
z95 = stats.norm.ppf(0.975)
ml["CI low"], ml["CI high"] = ml["Coef."] - z95 * ml["Std. Err."], ml["Coef."] + z95 * ml["Std. Err."]

print("Treatment-effects model, maximum likelihood")
print(ml.round(4).to_string())

rho, sigma = np.tanh(opt.x[-2]), np.exp(opt.x[-1])
idx = [i for i, c in enumerate(Xo.columns) if c != "const"]
wald = opt.x[idx] @ np.linalg.solve(V_ml[np.ix_(idx, idx)], opt.x[idx])
lr = 2 * (-opt.fun - (ols0.llf + probit0.llf))
print(f"\nLog likelihood = {-opt.fun:.3f}   Wald chi2(6) = {wald:.2f}")

# standard error ของ rho, sigma และ lambda ด้วย delta method
V_aux = V_ml[-2:, -2:]
lam, grad_lam = rho * sigma, np.array([sigma * (1 - rho**2), rho * sigma])
se_lam = np.sqrt(grad_lam @ V_aux @ grad_lam)
ci_aux = ml[["CI low", "CI high"]].to_numpy()[-2:]
derived = pd.DataFrame([[rho, (1 - rho**2) * np.sqrt(V_aux[0, 0]), *np.tanh(ci_aux[0])],
                        [sigma, sigma * np.sqrt(V_aux[1, 1]), *np.exp(ci_aux[1])],
                        [lam, se_lam, lam - z95 * se_lam, lam + z95 * se_lam]],
                       index=["rho", "sigma", "lambda"], columns=["Estimate", "Std. Err.", "CI low", "CI high"])
print(derived.round(4).to_string())
print(f"LR test of rho = 0: chi2(1) = {lr:.2f}   p = {stats.chi2.sf(lr, 1):.4f}")

# %% [markdown]
# ### การตีความผลลัพธ์
#
# ค่าประมาณผลของประกันจากแบบจำลองนี้เท่ากับ −1.4129 ซึ่งมีขนาดใหญ่กว่าค่าประมาณ 2SLS (−0.8976) และมี standard error 0.0821 ซึ่งต่ำกว่าของ 2SLS (0.2211) อย่างชัดเจน ความแม่นยำที่เพิ่มขึ้นมาจากข้อสมมติเรื่องการแจกแจง มิใช่จากข้อมูลที่เพิ่มขึ้น สหสัมพันธ์ $\rho$ เท่ากับ 0.6517 และการทดสอบ LR ปฏิเสธ $\rho=0$ ที่ระดับนัยสำคัญร้อยละ 1 ($\chi^2$ เท่ากับ 86.80) ภายใต้แบบจำลองนี้ ปัจจัยที่ไม่ได้สังเกตซึ่งเพิ่มโอกาสมีประกันจึงสัมพันธ์กับรายจ่ายค่ายาที่สูงขึ้น ทิศทางนี้สอดคล้องกับการทดสอบ DWH ในหัวข้อที่ 5
#
# ภายใต้ข้อสมมติของแบบจำลอง ค่าประมาณ −1.4129 หมายความว่า ประกันลดรายจ่ายค่ายาที่ผู้ป่วยจ่ายเองลงราวร้อยละ 76 ซึ่งมากกว่าผลจาก 2SLS ที่ลดลงราวร้อยละ 59 ในสมการการเลือก สัมประสิทธิ์ของ `ssiratio` เท่ากับ −0.4719 (z เท่ากับ −13.69) เมื่อควบคุมตัวแปรอื่นแล้ว ผู้ที่มีสัดส่วนรายได้จากระบบประกันสังคมสูงจึงมีโอกาสมีประกันต่ำกว่า ซึ่งเป็นทิศทางเดียวกับขั้นที่ 1 ของ 2SLS ส่วนผู้ที่มีรายได้สูงกว่ามีโอกาสมีประกันสูงกว่า และผู้ที่อายุมากกว่ามีโอกาสมีประกันต่ำกว่า
#
# ### ข้อจำกัดและข้อผิดพลาดที่พบบ่อย
#
# ค่าประมาณที่ต่างจาก 2SLS อย่างชัดเจนอาจสะท้อนว่าข้อสมมติการแจกแจงปกติร่วมไม่เหมาะกับข้อมูล แบบจำลองนี้สามารถประมาณค่าได้แม้ไม่มีตัวแปรเครื่องมือ โดยอาศัยความไม่เป็นเชิงเส้นของ probit เพียงอย่างเดียว ผลลัพธ์ในกรณีเช่นนั้นไวต่อรูปแบบของฟังก์ชันมาก จึงควรมีตัวแปรเครื่องมือที่มีเหตุผลรองรับเสมอ
#
# ทั้งนี้ ตัวแปรภายในที่เป็นตัวแปรหุ่นไม่ได้ทำให้ 2SLS ใช้ไม่ได้ ขั้นที่ 1 เป็นเพียงการฉายเชิงเส้น (linear projection) ข้อผิดพลาดที่พบบ่อยคือการนำค่าพยากรณ์จาก probit ไปแทนตัวแปรภายในในขั้นที่ 2 โดยตรง วิธีดังกล่าวสอดคล้องเฉพาะเมื่อกำหนดรูปแบบของ probit ถูกต้อง

# %% [markdown]
# ## 8. การวินิจฉัยตัวแปรเครื่องมืออ่อน
#
# ### แนวคิดและแบบจำลอง
#
# ตัวแปรเครื่องมืออ่อนคือตัวแปรเครื่องมือที่สัมพันธ์กับตัวแปรภายในน้อยหลังควบคุมตัวแปรภายนอกแล้ว ในกรณีนี้ การแจกแจงเชิงเส้นกำกับประมาณการแจกแจงในตัวอย่างจำกัดได้ไม่แม่นยำ แม้มีหน่วยสังเกตหลายพันราย ผลที่ตามมาคือ 2SLS มักมีความเอนเอียงเข้าหา OLS และการทดสอบ Wald อาจปฏิเสธสมมติฐานหลักบ่อยกว่าระดับนัยสำคัญที่กำหนด โดยความรุนแรงขึ้นกับสหสัมพันธ์ระหว่างตัวคลาดเคลื่อนของสมการเชิงโครงสร้างกับของขั้นที่ 1
#
# การวินิจฉัยใช้สถิติจากขั้นที่ 1 ได้แก่ partial R-squared ซึ่งวัดสัดส่วนความผันแปรของตัวแปรภายในที่ตัวแปรเครื่องมืออธิบายได้หลังควบคุม $\mathbf{x}_2$ (เมื่อมีตัวแปรภายใน 1 ตัว ค่านี้เท่ากับ Shea's partial R-squared ในผลลัพธ์ของ Stata) และสถิติ F ของสมมติฐานว่าสัมประสิทธิ์ของตัวแปรเครื่องมือเท่ากับ 0 ทุกตัว สถิติ F แบบไม่ robust คือ
#
# $$ F = \frac{(SSR_r - SSR_u)/m}{SSR_u/(n-k)} $$
#
# โดย $SSR_r$ และ $SSR_u$ คือผลรวมกำลังสองของเศษเหลือจากขั้นที่ 1 ที่ไม่มีและมีตัวแปรเครื่องมือ $m$ คือจำนวนตัวแปรเครื่องมือ $n$ คือขนาดตัวอย่าง และ $k$ คือจำนวนพารามิเตอร์ทั้งหมดในสมการขั้นที่ 1 รวมค่าคงที่ เมื่อมีตัวแปรภายใน 1 ตัว สถิตินี้เท่ากับ minimum eigenvalue statistic ที่ Stata รายงาน
#
# ### ข้อสมมติ
#
# การวินิจฉัยในหัวข้อนี้สมมติว่าตัวแปรเครื่องมือสมเหตุสมผล และพิจารณาเฉพาะความเกี่ยวข้อง ค่าวิกฤตของ Stock-Yogo สร้างขึ้นภายใต้ข้อสมมติว่าตัวคลาดเคลื่อนเป็นอิสระต่อกันและมีความแปรปรวนคงที่ จึงใช้เทียบกับ minimum eigenvalue statistic ซึ่งเป็นสถิติแบบไม่ robust เท่านั้น สถิติ F แบบ robust ไม่มีค่าวิกฤตชุดนี้รองรับ การแสดงค่าทั้ง 2 แบบจึงต้องระบุชื่อให้ชัดเจน
#
# ### คำสั่งใน Stata และ Python
#
# | Stata | Python |
# |---|---|
# | `correlate hi_empunion ssiratio lowincome multlc firmsz if linc!=.` | `dfe[...].corr()` |
# | `estat firststage, forcenonrobust all` | ฟังก์ชัน `first_stage_stats` |
# | `scalar me1 = r(mineig)` | คอลัมน์ `Non-robust F (min. eigenvalue)` |
#
# ### ความหมายของค่าที่พิมพ์
#
# ตารางค่าวิกฤตมี 2 เกณฑ์ เกณฑ์แรกคือ relative bias ซึ่งกำหนดความเอนเอียงสูงสุดของ 2SLS เทียบกับ OLS ที่ยอมรับได้ เกณฑ์นี้ใช้ได้เมื่อจำนวนตัวแปรเครื่องมือมากกว่าจำนวนตัวแปรภายในอย่างน้อย 2 ตัว จึงไม่มีค่าสำหรับแบบจำลองที่มีตัวแปรเครื่องมือ 1 ตัว เกณฑ์ที่ 2 คือ size ซึ่งกำหนดอัตราการปฏิเสธสูงสุดที่ยอมรับได้ของการทดสอบ Wald ที่ตั้งระดับนัยสำคัญไว้ร้อยละ 5 โดยแยกค่าวิกฤตของ 2SLS และ LIML ในกรณีตัวแปรเครื่องมือ 4 ตัว ค่าวิกฤตของ LIML ต่ำกว่าของ 2SLS มาก สมมติฐานหลักคือตัวแปรเครื่องมืออ่อน หากสถิติสูงกว่าค่าวิกฤตในคอลัมน์ใด จึงปฏิเสธสมมติฐานว่าตัวแปรเครื่องมืออ่อนตามเกณฑ์ของคอลัมน์นั้น

# %%
print("Correlation matrix (observations with non-missing linc)")
print(dfe[[endog_var] + z_all].corr().round(4).to_string())


def first_stage_stats(z_names):
    """สถิติของขั้นที่ 1 สำหรับชุดตัวแปรเครื่องมือที่กำหนด"""
    X_full = pd.concat([dfe[z_names], X2], axis=1)
    full = sm.OLS(dfe[endog_var], X_full).fit()
    restricted = sm.OLS(dfe[endog_var], X2).fit()
    m = len(z_names)
    robust = full.get_robustcov_results(cov_type="HC1", use_t=True).f_test(np.eye(X_full.shape[1])[:m])
    f_nonrobust = ((restricted.ssr - full.ssr) / m) / full.mse_resid
    return {"R-sq.": full.rsquared, "Adj. R-sq.": full.rsquared_adj, "Partial R-sq.": 1 - full.ssr / restricted.ssr,
            "Robust F": float(np.squeeze(robust.fvalue)), "Non-robust F (min. eigenvalue)": f_nonrobust,
            "df1": m, "df2": int(full.df_resid)}


fs_table = pd.DataFrame({"ssiratio only": first_stage_stats(["ssiratio"]),
                         "all 4 instruments": first_stage_stats(z_all)}).T
fs_table[["df1", "df2"]] = fs_table[["df1", "df2"]].astype(int)
print("\nFirst-stage statistics for hi_empunion")
print(fs_table.round(4).to_string())

# %%
# ค่าวิกฤตจากผลลัพธ์ของ Stata ในสไลด์บรรยาย (ไฟล์ PDF) หน้า 15 (ตัวแปรเครื่องมือ 1 ตัว) และหน้า 16 (4 ตัว)
bias_cv = pd.DataFrame({"5%": [np.nan, 16.85], "10%": [np.nan, 10.27], "20%": [np.nan, 6.71], "30%": [np.nan, 5.34]},
                       index=["1 instrument:  2SLS relative bias", "4 instruments: 2SLS relative bias"])
size_cv = pd.DataFrame({"10%": [16.38, 16.38, 24.58, 5.44], "15%": [8.96, 8.96, 13.96, 3.87],
                        "20%": [6.66, 6.66, 10.26, 3.30], "25%": [5.53, 5.53, 8.31, 2.98]},
                       index=["1 instrument:  2SLS size of nominal 5% Wald test", "1 instrument:  LIML size of nominal 5% Wald test",
                              "4 instruments: 2SLS size of nominal 5% Wald test", "4 instruments: LIML size of nominal 5% Wald test"])
print("Stock-Yogo critical values, 1 endogenous regressor (Stata output, lecture PDF p. 15-16)")
print("H0: instruments are weak; compare with the minimum eigenvalue statistic")
print("\nMaximal relative bias")
print(bias_cv.to_string(na_rep="n/a"))
print("\nMaximal size")
print(size_cv.to_string())
me1, me4 = fs_table["Non-robust F (min. eigenvalue)"]
print(f"\nMinimum eigenvalue statistic, ssiratio only:     {me1:.3f}")
print(f"Minimum eigenvalue statistic, all 4 instruments: {me4:.3f}")

# %% [markdown]
# ### การตีความผลลัพธ์
#
# สหสัมพันธ์ระหว่าง `hi_empunion` กับตัวแปรเครื่องมือมีค่าต่ำทุกตัว ค่าสัมบูรณ์สูงสุดคือ 0.2124 ของ `ssiratio` และต่ำสุดคือ 0.0374 ของ `firmsz` ค่า partial R-squared ของ `ssiratio` เท่ากับ 0.0179 กล่าวคือ ตัวแปรเครื่องมือนี้อธิบายความผันแปรของการมีประกันหลังควบคุมตัวแปรอื่นได้เพียงร้อยละ 1.79 ซึ่งเป็นสาเหตุที่ standard error ของ 2SLS สูงกว่าของ OLS มาก
#
# สถิติ F ของ `ssiratio` มี 2 ค่า ค่าแบบ robust เท่ากับ 65.76 และค่าแบบไม่ robust เท่ากับ 183.98 ซึ่งเป็นค่าเดียวกับ minimum eigenvalue statistic ความแตกต่างระหว่าง 2 ค่าอาจสะท้อนความแปรปรวนไม่คงที่ในขั้นที่ 1 และอิทธิพลของหน่วยสังเกตที่มีค่า `ssiratio` สูงผิดปกติ ซึ่งแบบฝึกหัดท้ายบทข้อ 1 ให้พิจารณา การเทียบกับ Stock-Yogo ใช้ค่า 183.98 ซึ่งสูงกว่าค่าวิกฤต 16.38 ภายใต้ข้อสมมติของ Stock และ Yogo ผลนี้ปฏิเสธสมมติฐานว่าตัวแปรเครื่องมืออ่อนตามเกณฑ์ขนาดการทดสอบ (size) ร้อยละ 10 หากความแปรปรวนไม่คงที่ ผลการเทียบนี้เป็นเพียงแนวทางเบื้องต้น จึงควรรายงานสถิติ F แบบ robust ควบคู่กัน
#
# เมื่อใช้ตัวแปรเครื่องมือครบ 4 ตัว minimum eigenvalue statistic เท่ากับ 62.749 ซึ่งสูงกว่าทั้งค่าวิกฤต 24.58 ของเกณฑ์ size ร้อยละ 10 และค่าวิกฤต 16.85 ของเกณฑ์ relative bias ร้อยละ 5 ส่วนสถิติ F แบบ robust เท่ากับ 44.82 ตัวแปรเครื่องมือทั้ง 2 ชุดจึงไม่แสดงปัญหาความอ่อนตามเกณฑ์เหล่านี้
#
# ### ข้อจำกัดและข้อผิดพลาดที่พบบ่อย
#
# ข้อผิดพลาดที่พบบ่อยคือการนำสถิติ F แบบ robust ไปเทียบกับค่าวิกฤตของ Stock-Yogo และการอ่านค่า 16.38 เป็นเกณฑ์ความเอนเอียงร้อยละ 10 ทั้งที่ค่านี้เป็นเกณฑ์ size นอกจากนี้ ความแข็งแรงของตัวแปรเครื่องมือไม่เกี่ยวข้องกับความสมเหตุสมผล ตัวแปรเครื่องมือ 4 ตัวในบทนี้ผ่านเกณฑ์ความแข็งแรง แต่การทดสอบ Hansen J ในหัวข้อที่ 6 ปฏิเสธสมมติฐานว่าเงื่อนไขโมเมนต์ทุกข้อเป็นจริงพร้อมกัน

# %% [markdown]
# ### การเปรียบเทียบแบบจำลองที่ใช้ตัวแปรเครื่องมือทีละตัว
#
# การเปรียบเทียบนี้ใช้แบบจำลองที่ระบุค่าได้พอดี 4 แบบจำลอง โดยแต่ละแบบจำลองใช้ตัวแปรเครื่องมือต่างกัน ผลแสดงให้เห็นว่า ค่าประมาณจากตัวแปรเครื่องมือแต่ละตัวต่างกันเพียงใด ซึ่งช่วยประกอบการอ่านผลการทดสอบ Hansen J ในหัวข้อที่ 6 แต่ไม่สามารถระบุได้ว่าตัวแปรเครื่องมือตัวใดเป็นปัญหา แต่ละแบบจำลองใช้คำสั่ง `ivregress 2sls ldrugexp (hi_empunion = z) $x2list, vce(robust)` โดย `z` คือตัวแปรเครื่องมือ 1 ตัว ตารางแสดงสัมประสิทธิ์และ robust standard error พร้อม minimum eigenvalue statistic ของแต่ละแบบจำลอง ส่วนรูปแสดงช่วงความเชื่อมั่นร้อยละ 95 ของสัมประสิทธิ์ `hi_empunion`

# %%
single = {z: IV2SLS(y, X2, D, dfe[[z]]).fit(cov_type="robust") for z in z_all}
columns = {"OLS0": (ols.params, ols.bse)}
columns.update({f"IV: {z}": (m.params, m.std_errors) for z, m in single.items()})
print("OLS and just-identified 2SLS estimates")
print(estimates_table(columns))
print("Robust standard errors in parentheses")

strength = pd.DataFrame({z: first_stage_stats([z]) for z in z_all}).T
print("\nInstrument strength, one instrument at a time")
print(strength[["Partial R-sq.", "Robust F", "Non-robust F (min. eigenvalue)"]].round(4).to_string())

# %%
labels = ["OLS"] + [f"IV: {z}" for z in z_all] + ["2SLS: all 4"]
twosls_all = IV2SLS(y, X2, D, dfe[z_all]).fit(cov_type="robust")
b = [ols.params[endog_var]] + [m.params[endog_var] for m in single.values()] + [twosls_all.params[endog_var]]
s = [ols.bse[endog_var]] + [m.std_errors[endog_var] for m in single.values()] + [twosls_all.std_errors[endog_var]]

fig, ax = plt.subplots(figsize=(8, 4))
pos = np.arange(len(labels))[::-1]
ax.errorbar(b, pos, xerr=1.96 * np.array(s), fmt="o", color="#1f4e79", capsize=4)
ax.axvline(0, color="gray", linewidth=1, linestyle="--")
ax.set_yticks(pos)
ax.set_yticklabels(labels)
ax.set_xlabel("Coefficient of hi_empunion (95% Wald confidence interval)")
ax.set_title("Estimated effect of insurance by estimator and instrument")
fig.tight_layout()
plt.show()

# %% [markdown]
# ### การตีความผลลัพธ์
#
# ค่าประมาณเปลี่ยนไปมากตามตัวแปรเครื่องมือที่ใช้ `ssiratio` ให้ค่า −0.8976 และ `multlc` ให้ค่า −1.3459 ซึ่งมีช่วงความเชื่อมั่นซ้อนทับกัน ส่วน `lowincome` ให้ค่า 0.1170 (standard error 0.3594) ซึ่งไม่แตกต่างจาก 0 อย่างมีนัยสำคัญที่ระดับร้อยละ 5 ค่านี้มีเครื่องหมายตรงข้ามกับค่าประมาณจากตัวแปรเครื่องมืออีก 3 ตัว ความแตกต่างดังกล่าวสอดคล้องกับการปฏิเสธของการทดสอบ Hansen J เมื่อใช้ตัวแปรเครื่องมือครบ 4 ตัว สถานะผู้มีรายได้น้อยอาจมีผลโดยตรงต่อรายจ่ายที่ผู้ป่วยจ่ายเอง เช่น ผ่านโครงการช่วยเหลือผู้มีรายได้น้อย ซึ่งขัดกับเงื่อนไขความสมเหตุสมผล
#
# `firmsz` ให้ค่าประมาณ −2.9323 โดยมี standard error สูงถึง 1.4025 และมี minimum eigenvalue statistic เพียง 9.96 ค่านี้สูงกว่าค่าวิกฤต 8.96 ของเกณฑ์ size ร้อยละ 15 แต่ต่ำกว่า 16.38 ของเกณฑ์ร้อยละ 10 การทดสอบ Wald ที่ใช้ `firmsz` จึงอาจมีอัตราการปฏิเสธจริงสูงกว่าร้อยละ 10 และช่วงความเชื่อมั่นแบบ Wald ของตัวแปรนี้ในรูปอาจครอบคลุมค่าจริงด้วยความน่าจะเป็นต่ำกว่าร้อยละ 95 ส่วน `lowincome` (54.33) และ `multlc` (55.16) ผ่านเกณฑ์ร้อยละ 10 ทั้ง 2 ตัว
#
# ### ข้อจำกัดและข้อผิดพลาดที่พบบ่อย
#
# ค่าประมาณที่ต่างกันไม่ได้บ่งชี้โดยตัวเองว่าตัวแปรเครื่องมือตัวใดไม่สมเหตุสมผล ความแตกต่างอาจเกิดจากความคลาดเคลื่อนจากการสุ่ม จากความไม่สมเหตุสมผล หรือจากการที่ตัวแปรเครื่องมือแต่ละตัวระบุ LATE ของกลุ่มประชากรที่ต่างกัน การเลือกรายงานเฉพาะตัวแปรเครื่องมือที่ให้ผลตามความคาดหมายจึงเป็นการปฏิบัติที่ไม่เหมาะสม

# %% [markdown]
# ## 9. คุณสมบัติในตัวอย่างจำกัด
#
# ### แนวคิดและแบบจำลอง
#
# ตัวประมาณค่า IV มีความสอดคล้อง แต่มีความเอนเอียงในตัวอย่างจำกัด ความเอนเอียงของ 2SLS เกิดจากค่าพยากรณ์ในขั้นที่ 1 ซึ่งประมาณจากข้อมูลชุดเดียวกัน จึงมีส่วนของตัวคลาดเคลื่อน $v_i$ ปนอยู่ ปัญหานี้รุนแรงขึ้นเมื่อตัวแปรเครื่องมืออ่อนหรือมีจำนวนมาก การจำลองข้อมูล (Monte Carlo simulation) แสดงคุณสมบัตินี้ได้โดยตรง เนื่องจากผู้วิเคราะห์กำหนดค่าจริงของพารามิเตอร์เอง กระบวนการสร้างข้อมูลคือ
#
# $$ y_i = \beta x_i + u_i, \qquad x_i = \pi\sum_{j=1}^{4} z_{ij} + v_i, \qquad \text{Corr}(u_i,v_i)=0.6, \qquad \beta = 0 $$
#
# ### ข้อสมมติ
#
# การจำลองใช้ขนาดตัวอย่าง 500 หน่วย และทำ 2,000 รอบในแต่ละกรณี ตัวแปรเครื่องมือทั้ง 4 ตัวและตัวคลาดเคลื่อนสุ่มจากการแจกแจงปกติมาตรฐาน โดยตัวแปรเครื่องมือเป็นอิสระจากตัวคลาดเคลื่อน ตัวแปรเครื่องมือจึงสมเหตุสมผลและตัวคลาดเคลื่อนมีความแปรปรวนคงที่ ความแตกต่างระหว่าง 2 กรณีจึงเกิดจากความแข็งแรงของตัวแปรเครื่องมือเท่านั้น ค่า $\pi$ กำหนดจาก $n\pi^2$ เท่ากับ 1 ในกรณีอ่อน และ 45 ในกรณีแข็งแรง ซึ่งทำให้ค่าเฉลี่ยของสถิติ F ในขั้นที่ 1 ใกล้เคียง 2 และ 46 ตามลำดับ
#
# ### คำสั่งใน Stata และ Python
#
# ใน Stata สามารถจำลองข้อมูลแบบเดียวกันได้ด้วยคำสั่ง `simulate` ร่วมกับ `ivregress` ส่วน Python ใช้การวนซ้ำด้วย `numpy` โดยคำนวณ OLS, 2SLS และ LIML จากสูตร k-class ซึ่งอธิบายในหัวข้อที่ 10
#
# ### ความหมายของค่าที่พิมพ์
#
# ค่ามัธยฐานของค่าประมาณควรใกล้ 0 หากตัวประมาณค่าไม่มีความเอนเอียงเชิงมัธยฐาน IQR คือพิสัยระหว่างควอไทล์ซึ่งวัดการกระจาย และ Rejection rate คือสัดส่วนของรอบที่การทดสอบ Wald ปฏิเสธ $\beta=0$ ที่ระดับร้อยละ 5 ซึ่งควรใกล้ 0.05 เนื่องจากค่าจริงเท่ากับ 0

# %%
REPS = 2000      # จำนวนรอบของการจำลอง
N_SIM = 500      # ขนาดตัวอย่างต่อรอบ
K_SIM = 4        # จำนวนตัวแปรเครื่องมือ
RHO_SIM = 0.6    # สหสัมพันธ์ระหว่าง u และ v


def simulate_iv(n_pi_sq, seed):
    """คืนค่าสถิติ F และค่าประมาณกับผลการทดสอบ Wald ของ OLS, 2SLS และ LIML"""
    rng = np.random.default_rng(seed)
    pi = np.sqrt(n_pi_sq / N_SIM)
    est, reject, f_stat = np.empty((REPS, 3)), np.empty((REPS, 3)), np.empty(REPS)
    for r in range(REPS):
        z = rng.standard_normal((N_SIM, K_SIM))
        v = rng.standard_normal(N_SIM)
        u = RHO_SIM * v + np.sqrt(1 - RHO_SIM**2) * rng.standard_normal(N_SIM)
        yx = np.column_stack([u, pi * z.sum(axis=1) + v])          # beta = 0 ดังนั้น y = u
        total = yx.T @ yx
        zyx = z.T @ yx
        resid = total - zyx.T @ np.linalg.solve(z.T @ z, zyx)      # ผลคูณไขว้ของเศษเหลือจากการถดถอยบน z
        f_stat[r] = ((total - resid)[1, 1] / K_SIM) / (resid[1, 1] / (N_SIM - K_SIM))
        kappa = np.linalg.eigvals(np.linalg.solve(resid, total)).real.min()
        for c, k in enumerate((0.0, 1.0, kappa)):
            a = total - k * resid
            beta = a[1, 0] / a[1, 1]
            s2 = (total[0, 0] - 2 * beta * total[0, 1] + beta**2 * total[1, 1]) / N_SIM
            est[r, c] = beta
            reject[r, c] = abs(beta) > 1.96 * np.sqrt(s2 / a[1, 1])
    return f_stat, est, reject


sim = {"Weak": simulate_iv(1, seed=627), "Strong": simulate_iv(45, seed=628)}
rows = []
for case, (f_stat, est, reject) in sim.items():
    for c, name in enumerate(["OLS", "2SLS", "LIML"]):
        q25, q50, q75 = np.percentile(est[:, c], [25, 50, 75])
        rows.append([case, f_stat.mean(), name, q50, q75 - q25, reject[:, c].mean()])
sim_table = pd.DataFrame(rows, columns=["Instruments", "Mean F", "Estimator", "Median", "IQR", "Rejection rate"])
print(f"Monte Carlo simulation: {REPS} replications, n = {N_SIM}, {K_SIM} instruments, true beta = 0")
print(sim_table.round(3).to_string(index=False))
print("\nReplications outside the plotted range (-1.5, 1.5)")
for case, (_, est, _) in sim.items():
    outside = (np.abs(est) > 1.5).sum(axis=0)
    print(f"{case}: 2SLS {outside[1]}, LIML {outside[2]}")

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
bins = np.linspace(-1.5, 1.5, 61)
for ax, (case, (f_stat, est, _)) in zip(axes, sim.items()):
    for c, (name, color) in enumerate([("OLS", "gray"), ("2SLS", "#1f4e79"), ("LIML", "#c55a11")]):
        ax.hist(est[:, c], bins=bins, histtype="step", linewidth=1.6, color=color, label=name)
    ax.axvline(0, color="black", linewidth=1, linestyle="--")
    ax.set_title(f"{case} instruments (mean first-stage F = {f_stat.mean():.1f})")
    ax.set_xlabel("Estimate of beta (true value = 0)")
axes[0].set_ylabel("Replications")
axes[0].legend()
fig.tight_layout()
plt.show()

# %% [markdown]
# ### การตีความผลลัพธ์
#
# เมื่อตัวแปรเครื่องมืออ่อน ค่ามัธยฐานของ 2SLS อยู่ราวกึ่งกลางระหว่างค่าจริงกับค่ามัธยฐานของ OLS และการทดสอบ Wald ปฏิเสธสมมติฐานหลักที่เป็นจริงบ่อยกว่าร้อยละ 5 หลายเท่า ค่ามัธยฐานของ LIML ใกล้ค่าจริงมากกว่า 2SLS แต่ LIML มีการกระจายกว้างกว่ามาก และอัตราการปฏิเสธยังคงสูงกว่าร้อยละ 5 รูปแสดงเฉพาะค่าประมาณระหว่าง −1.5 ถึง 1.5 ขณะที่ค่าประมาณของ LIML ในกรณีนี้อยู่นอกช่วงดังกล่าวราวร้อยละ 13 ของรอบทั้งหมด
#
# เมื่อตัวแปรเครื่องมือแข็งแรง ค่ามัธยฐานของ 2SLS และ LIML ใกล้ 0 ทั้งคู่ และอัตราการปฏิเสธใกล้ร้อยละ 5 ส่วน OLS ยังคงห่างจากค่าจริง ค่าตัวเลขเปลี่ยนแปลงได้ตาม seed และจำนวนรอบ แต่ทิศทางและขนาดโดยรวมใกล้เคียงกัน
#
# ### ข้อจำกัดและข้อผิดพลาดที่พบบ่อย
#
# ผลการจำลองขึ้นกับกระบวนการสร้างข้อมูลที่กำหนด โดยเฉพาะสหสัมพันธ์ระหว่าง $u_i$ และ $v_i$ จำนวนตัวแปรเครื่องมือ และการแจกแจงของตัวคลาดเคลื่อน จึงไม่ควรนำขนาดความเอนเอียงในตารางไปใช้กับข้อมูล MEPS โดยตรง ทั้งนี้ ตารางรายงานค่ามัธยฐานแทนค่าเฉลี่ย เนื่องจากการแจกแจงของ LIML ในตัวอย่างจำกัดไม่มีค่าคาดหมาย ค่าเฉลี่ยจากการจำลองจึงไม่มีเสถียรภาพ

# %% [markdown]
# ## 10. LIML และ JIVE
#
# ### แนวคิดและแบบจำลอง
#
# LIML และ JIVE เป็นทางเลือกแทน 2SLS เมื่อตัวแปรเครื่องมืออ่อนหรือมีจำนวนมาก เมื่อขนาดตัวอย่างใหญ่และตัวแปรเครื่องมือไม่อ่อน ตัวประมาณค่าเหล่านี้มีการแจกแจงใกล้เคียงกับ 2SLS แต่อาจมีความเอนเอียงน้อยกว่าในตัวอย่างจำกัด ตัวประมาณค่า LIML อยู่ในกลุ่ม k-class ซึ่งเขียนได้ดังนี้ โดย $k$ ในหัวข้อนี้คือพารามิเตอร์ของกลุ่ม k-class มิใช่จำนวนพารามิเตอร์
#
# $$ \hat{\boldsymbol\beta}_{k} = \left[\mathbf{X}'(\mathbf{I}-k\mathbf{M}_Z)\mathbf{X}\right]^{-1}\mathbf{X}'(\mathbf{I}-k\mathbf{M}_Z)\mathbf{y}, \qquad \mathbf{M}_Z = \mathbf{I}-\mathbf{Z}(\mathbf{Z}'\mathbf{Z})^{-1}\mathbf{Z}' $$
#
# ค่า $k=0$ ให้ OLS ค่า $k=1$ ให้ 2SLS ส่วน LIML ใช้ $k=\hat\kappa \geq 1$ ซึ่งคำนวณจากค่าลักษณะเฉพาะ (eigenvalue) ต่ำสุดของเมทริกซ์ที่สร้างจากเศษเหลือของ $y$ และตัวแปรภายใน
#
# ตัวประมาณค่า JIVE ลดความเอนเอียงด้วยการคำนวณค่าพยากรณ์ขั้นที่ 1 ของหน่วยสังเกต $i$ จากข้อมูลที่ไม่รวมหน่วยสังเกต $i$ เอง ค่าพยากรณ์จึงไม่มีส่วนของ $v_i$ ปนอยู่
#
# $$ \tilde D_i = \frac{\hat D_i - h_i D_i}{1-h_i}, \qquad h_i = \mathbf{z}_i'(\mathbf{Z}'\mathbf{Z})^{-1}\mathbf{z}_i, \qquad \hat{\boldsymbol\beta}_{JIVE} = (\tilde{\mathbf X}'\mathbf{X})^{-1}\tilde{\mathbf X}'\mathbf{y} $$
#
# โดย $\tilde{\mathbf X}$ คือ $\mathbf{X}$ ที่แทนตัวแปรภายในด้วย $\tilde D_i$
#
# ### ข้อสมมติ
#
# ตัวประมาณค่าทั้งหมดยังคงต้องการตัวแปรเครื่องมือที่สมเหตุสมผล LIML และ JIVE บรรเทาปัญหาความอ่อน แต่ไม่ได้แก้ปัญหาความไม่สมเหตุสมผล คำว่า limited information หมายความว่า ตัวประมาณค่าใช้สมการเชิงโครงสร้างที่สนใจเพียงสมการเดียวร่วมกับสมการขั้นที่ 1 โดยไม่ต้องกำหนดสมการเชิงโครงสร้างอื่นของระบบ ส่วน maximum likelihood หมายถึงการหาค่าสูงสุดของฟังก์ชันความควรจะเป็นภายใต้การแจกแจงปกติ อย่างไรก็ตาม ความสอดคล้องของตัวประมาณค่าไม่ได้อาศัยการแจกแจงปกติ
#
# ### คำสั่งใน Stata และ Python
#
# | ชื่อในตาราง | Stata | Python |
# |---|---|---|
# | `TWOSLS` | `ivregress 2sls $ivmodel, vce(robust)` | `IV2SLS(...).fit(cov_type="robust")` |
# | `LIML` | `ivregress liml $ivmodel, vce(robust)` | `IVLIML(...).fit(cov_type="robust")` |
# | `JIVE` | `jive $ivmodel, robust` | คำนวณจากสูตรด้วย `numpy` |
# | `GMM_het` | `ivregress gmm $ivmodel, wmatrix(robust)` | `IVGMM(...).fit(cov_type="robust")` |
# | `IVREG2` | `ivreg2 $ivmodel, gmm2s robust` | คำนวณจากสูตรด้วย `numpy` |
#
# `GMM_het` และ `IVREG2` ให้สัมประสิทธิ์เดียวกัน แต่คำนวณความแปรปรวนต่างกัน `ivreg2` ใช้ $n(\mathbf{X}'\mathbf{Z}\hat{\mathbf S}^{-1}\mathbf{Z}'\mathbf{X})^{-1}$ โดยคำนวณ $\hat{\mathbf S}$ จากเศษเหลือของ 2SLS ส่วน `ivregress gmm` คำนวณความแปรปรวนใหม่จากเศษเหลือของ GMM
#
# ### ความหมายของค่าที่พิมพ์
#
# ทุกคอลัมน์ใช้ตัวแปรเครื่องมือครบ 4 ตัว แถวบนคือสัมประสิทธิ์ และแถวล่างในวงเล็บคือ standard error แบบ robust ค่า kappa คือค่า $\hat\kappa$ ที่ LIML ใช้ในสูตร k-class ส่วนบรรทัดสุดท้ายคือผลต่างของสัมประสิทธิ์ `hi_empunion` ระหว่าง 2SLS กับ LIML

# %%
liml = IVLIML(y, X2, D, dfe[z_all]).fit(cov_type="robust")

X_m = pd.concat([D, X2], axis=1)
Z_m = pd.concat([X2, dfe[z_all]], axis=1).to_numpy()
X_v, d_v = X_m.to_numpy(), dfe[endog_var].to_numpy()

# JIVE: ค่าพยากรณ์ขั้นที่ 1 ที่ไม่ใช้หน่วยสังเกตของตนเอง
ZZ_inv = np.linalg.inv(Z_m.T @ Z_m)
leverage = np.einsum("ij,jk,ik->i", Z_m, ZZ_inv, Z_m)
d_hat = Z_m @ (ZZ_inv @ (Z_m.T @ d_v))
X_tilde = X_v.copy()
X_tilde[:, 0] = (d_hat - leverage * d_v) / (1 - leverage)
A_inv = np.linalg.inv(X_tilde.T @ X_v)
b_jive = A_inv @ (X_tilde.T @ y_v)
u_jive = y_v - X_v @ b_jive
V_jive = A_inv @ ((X_tilde.T * u_jive**2) @ X_tilde) @ A_inv.T

# GMM 2 ขั้นตามสูตรความแปรปรวนของ ivreg2
u_2sls = y_v - X_v @ twosls_all.params[X_m.columns].to_numpy()
S_hat = (Z_m.T * u_2sls**2) @ Z_m / n
XZ = X_v.T @ Z_m
V_ivreg2 = n * np.linalg.inv(XZ @ np.linalg.solve(S_hat, XZ.T))
b_ivreg2 = V_ivreg2 @ (XZ @ np.linalg.solve(S_hat, Z_m.T @ y_v)) / n


def as_pair(coef, cov):
    return pd.Series(coef, X_m.columns), pd.Series(np.sqrt(np.diag(cov)), X_m.columns)


print("Instruments: ssiratio, lowincome, multlc, firmsz")
print(estimates_table({"TWOSLS": (twosls_all.params, twosls_all.std_errors), "LIML": (liml.params, liml.std_errors),
                       "JIVE": as_pair(b_jive, V_jive), "GMM_het": (gmm_all.params, gmm_all.std_errors),
                       "IVREG2": as_pair(b_ivreg2, V_ivreg2)}))
print("Robust standard errors in parentheses")
print(f"\nLIML kappa = {liml.kappa:.4f}")
print(f"2SLS minus LIML, coefficient of hi_empunion = {twosls_all.params[endog_var] - liml.params[endog_var]:.4f}")

# %% [markdown]
# ### การตีความผลลัพธ์
#
# ค่าประมาณผลของประกันจาก 2SLS เท่ากับ −0.8623 จาก LIML เท่ากับ −0.9156 และจาก JIVE เท่ากับ −0.9129 ค่าประมาณจาก 2SLS กับ LIML ต่างกัน 0.0532 ซึ่งน้อยกว่า standard error (ราว 0.19 ถึง 0.20) มาก ส่วนค่า kappa เท่ากับ 1.0013 ค่าประมาณ 2SLS อยู่ใกล้ OLS มากกว่า LIML และ JIVE เล็กน้อย ซึ่งเป็นทิศทางที่สอดคล้องกับความเอนเอียงในตัวอย่างจำกัดของ 2SLS
#
# GMM ให้ค่า −0.8124 โดย standard error เท่ากับ 0.1846 ตามสูตรของ `ivregress` และ 0.1861 ตามสูตรของ `ivreg2` เมื่อแปลงเป็นร้อยละ ค่าประมาณทั้ง 5 คอลัมน์ให้ผลลดรายจ่ายราวร้อยละ 56 ถึง 60 ภายใต้ข้อสมมติว่าตัวแปรเครื่องมือทั้ง 4 ตัวสมเหตุสมผล ซึ่งเป็นข้อสมมติที่การทดสอบ Hansen J ไม่สนับสนุน
#
# ### ข้อจำกัดและข้อผิดพลาดที่พบบ่อย
#
# LIML มีหางของการแจกแจงหนากว่า 2SLS จึงอาจให้ค่าประมาณที่ผิดปกติในบางตัวอย่าง และ robust standard error ของ LIML ยังคงอาศัยทฤษฎีเชิงเส้นกำกับแบบปกติ จึงไม่ได้รับประกันระดับนัยสำคัญที่ถูกต้องเมื่อตัวแปรเครื่องมืออ่อนมาก นอกจากนี้ ความใกล้เคียงกันของตัวประมาณค่าทั้ง 5 ไม่ใช่หลักฐานของความสมเหตุสมผล เนื่องจากทุกคอลัมน์ใช้ตัวแปรเครื่องมือชุดเดียวกัน

# %% [markdown]
# ## สรุปท้ายบท
#
# บทนี้ประมาณผลของประกันสุขภาพจากนายจ้างหรือสหภาพแรงงานต่อรายจ่ายค่ายาที่ผู้สูงอายุจ่ายเอง OLS ให้ค่าประมาณ 0.0739 ขณะที่ 2SLS ที่ใช้ `ssiratio` ให้ค่า −0.8976 และแบบจำลองที่ใช้ `ssiratio` ร่วมกับ `multlc` ให้ค่าราว −0.99 ถึง −1.04 การทดสอบ DWH ปฏิเสธความเป็นตัวแปรภายนอกของการมีประกันที่ระดับนัยสำคัญร้อยละ 1 ข้อสรุปว่าประกันลดรายจ่ายที่ผู้ป่วยจ่ายเองจึงขึ้นกับข้อสมมติว่าตัวแปรเครื่องมือสมเหตุสมผล
#
# ความแข็งแรงและความสมเหตุสมผลเป็นคุณสมบัติ 2 ประการที่ต้องพิจารณาแยกกัน สถิติของขั้นที่ 1 ชี้ว่า `ssiratio` และตัวแปรเครื่องมือชุด 4 ตัวไม่อ่อนตามเกณฑ์ของ Stock-Yogo แต่การทดสอบ Hansen J ปฏิเสธสมมติฐานว่าเงื่อนไขโมเมนต์ทุกข้อเป็นจริงพร้อมกันเมื่อใช้ครบ 4 ตัว ($J$ เท่ากับ 11.5903 และ p-value เท่ากับ 0.0089) ส่วนการไม่ปฏิเสธในกรณีตัวแปรเครื่องมือ 2 ตัวไม่ได้พิสูจน์ความสมเหตุสมผล
#
# ในทางปฏิบัติ รายงานผลการศึกษาที่ใช้ IV ควรแสดงเหตุผลทางเศรษฐศาสตร์ของตัวแปรเครื่องมือ ผลขั้นที่ 1 พร้อมชื่อของสถิติ F ที่ใช้ ค่าประมาณจากตัวประมาณค่ามากกว่า 1 วิธี และความไวของผลลัพธ์ต่อการเลือกตัวแปรเครื่องมือ

# %% [markdown]
# ## แบบฝึกหัดท้ายบท
#
# 1. ตัดหน่วยสังเกตที่ `ssiratio` มีค่าเกิน 1 ออก แล้วประมาณแบบจำลอง 2SLS ที่ใช้ `ssiratio` เป็นตัวแปรเครื่องมืออีกครั้ง เปรียบเทียบสัมประสิทธิ์ของ `hi_empunion` และสถิติ F ทั้งแบบ robust และไม่ robust กับผลในบท พร้อมอธิบายว่าสถิติตัวใดเปลี่ยนมากที่สุดและเพราะเหตุใด
# 2. ประมาณแบบจำลอง GMM และทดสอบ Hansen J ด้วยตัวแปรเครื่องมือ 3 ตัว ได้แก่ `ssiratio`, `multlc` และ `firmsz` เปรียบเทียบผลกับกรณี 4 ตัว และอภิปรายบทบาทของ `lowincome`
# 3. ทดสอบ DWH โดยใช้ `lowincome` เป็นตัวแปรเครื่องมือเพียงตัวเดียว อธิบายเหตุผลที่ข้อสรุปอาจต่างจากกรณีที่ใช้ `ssiratio`
# 4. ประมาณแบบจำลอง 2SLS แยกตามเพศโดยใช้ `ssiratio` เป็นตัวแปรเครื่องมือ และตัด `female` ออกจากตัวแปรควบคุม เนื่องจากตัวแปรนี้มีค่าคงที่ภายในแต่ละกลุ่ม รายงานค่าประมาณ standard error และ minimum eigenvalue statistic ของแต่ละกลุ่ม ซึ่งคำนวณจากสูตรสถิติ F ในหัวข้อที่ 8 โดยใช้เฉพาะหน่วยสังเกตของกลุ่มนั้น แล้วอภิปรายว่าผลของประกันแตกต่างกันระหว่างกลุ่มหรือไม่
# 5. ปรับการจำลองในหัวข้อที่ 9 ให้มีตัวแปรเครื่องมือ 20 ตัว โดยลดค่า $n\pi^2$ จาก 45 เหลือ 9 เพื่อให้ความแข็งแรงรวมของตัวแปรเครื่องมือทั้งชุดเท่ากับกรณี 4 ตัว เปรียบเทียบค่ามัธยฐานและอัตราการปฏิเสธของ 2SLS และ LIML กับกรณี 4 ตัว แล้วอภิปรายผลของจำนวนตัวแปรเครื่องมือต่อความเอนเอียงของ 2SLS

# %% [markdown]
# ## เอกสารอ้างอิง
#
# Angrist, J. D., & Pischke, J.-S. (2009). *Mostly harmless econometrics: An empiricist's companion*. Princeton University Press.
#
# Cameron, A. C., & Trivedi, P. K. (2009). *Microeconometrics using Stata*. Stata Press.
