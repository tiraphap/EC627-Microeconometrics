# MIT License
# Copyright (c) 2026 Tiraphap Fakthong
# See LICENSE file for full license text.

# %% [markdown]
# # บทที่ 2 การจำลองข้อมูล (Chapter 2: Data Simulation)
#
# **EC627 เศรษฐมิติจุลภาค (Microeconometrics)** · รศ.ดร.ถิรภาพ ฟักทอง · คณะเศรษฐศาสตร์ มหาวิทยาลัยธรรมศาสตร์
#
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tiraphap/EC627-Microeconometrics/blob/master/scripts/Chap2_MonteCarlo.ipynb)

# %% [markdown]
# ## วัตถุประสงค์ของบท
#
# บทนี้อธิบายการใช้การจำลองแบบมอนติคาร์โล (Monte Carlo simulation) เพื่อศึกษาคุณสมบัติของตัวประมาณค่าและการทดสอบสมมติฐานในทางเศรษฐมิติ การจำลองมีประโยชน์ เนื่องจากผู้วิจัยเป็นผู้กำหนดกระบวนการสร้างข้อมูล (data-generating process: DGP) จึงทราบค่าจริงของพารามิเตอร์ และสามารถเทียบค่าประมาณกับค่าจริงได้โดยตรง
#
# เมื่อศึกษาบทนี้แล้ว นักศึกษาควรสามารถสร้างเลขสุ่มจากการแจกแจงที่ใช้บ่อย และเทียบผลกับค่าทางทฤษฎีได้ นอกจากนี้ ควรอธิบายทฤษฎีบทลิมิตเข้าสู่ส่วนกลาง (central limit theorem) จากการแจกแจงของค่าเฉลี่ยตัวอย่างได้ รวมทั้งออกแบบการจำลอง เพื่อประเมินความเอนเอียง (bias) ความถูกต้องของ standard error และขนาดของการทดสอบ (test size) ของวิธีกำลังสองน้อยที่สุด (ordinary least squares: OLS) ได้ ตลอดจนอธิบายผลของความคลาดเคลื่อนในการวัด (measurement error) และตัวแปรอธิบายภายใน (endogenous regressor) ต่อความคงเส้นคงวา (consistency) ของ OLS ได้

# %% [markdown]
# ## ข้อมูลและแหล่งอ้างอิงหลัก
#
# บทนี้ไม่ใช้ไฟล์ข้อมูล ข้อมูลทั้งหมดสร้างขึ้นจากเลขสุ่มภายใน notebook หน่วยสังเกตจึงเป็นค่าสุ่ม 1 ค่า หรือผลของการจำลอง 1 รอบ แล้วแต่หัวข้อ ตารางต่อไปนี้สรุปตัวแปรหลักของแต่ละหัวข้อ
#
# | ตัวแปร | ความหมาย | ชนิด |
# |---|---|---|
# | `x`, `uniform`, `stnormal`, `norm5and2` | ค่าสุ่มจากการแจกแจง Uniform(0,1), N(0,1) และ N(5, 2²) | ต่อเนื่อง |
# | `xt`, `xc`, `xf` | ค่าสุ่มจากการแจกแจง t(10), χ²(10) และ F(10,5) | ต่อเนื่อง |
# | `p1`, `trials`, `xbin` | ความน่าจะเป็น จำนวนครั้งของการทดลอง และค่าสุ่มทวินาม | ต่อเนื่อง และจำนวนนับ |
# | `xp`, `xp1`, `xp2` | ค่าสุ่มปัวซอง 2 แบบ และค่าสุ่ม negative binomial | จำนวนนับ |
# | `xbar` | ค่าเฉลี่ยของตัวอย่างขนาด 30 จากการจำลอง 1 รอบ | ต่อเนื่อง |
# | `b2f`, `se2f`, `t2f`, `reject2f`, `p2f` | ค่าประมาณ, standard error, ค่าสถิติ t, ผลการปฏิเสธสมมติฐานหลัก และ p-value ของ OLS จากการจำลอง 1 รอบ | ต่อเนื่อง ยกเว้น `reject2f` ซึ่งเป็น 0 หรือ 1 |
# | `xb`, `xg`, `xbh` | ค่าเฉลี่ยของปัวซองในแต่ละหน่วย ความแตกต่างที่สังเกตไม่ได้ และผลคูณของตัวแปรทั้ง 2 ตัว | ต่อเนื่อง |
# | `xstar`, `x`, `u`, `v`, `y` (หัวข้อ 6) | ตัวแปรอธิบายที่แท้จริง ตัวแปรอธิบายที่วัดได้ ค่าคลาดเคลื่อน ความคลาดเคลื่อนในการวัด และตัวแปรตาม | ต่อเนื่อง |
# | `X`, `Z`, `U`, `Y` (หัวข้อ 7) | ตัวแปรอธิบายภายใน ตัวแปรเครื่องมือ ค่าคลาดเคลื่อน และตัวแปรตาม โดย 1 แถวคือข้อมูล 1 ชุด | ต่อเนื่อง |
#
# เนื้อหาอ้างอิงบทที่ 4 ของ Cameron and Trivedi (2009)
#
# Stata และ NumPy ใช้ตัวสร้างเลขสุ่มคนละชนิด ค่า seed เดียวกันจึงให้ลำดับเลขสุ่มต่างกัน และตัวเลขใน notebook นี้ย่อมไม่เท่ากับผลของ Stata ในสไลด์บรรยาย (ไฟล์ PDF) การเปรียบเทียบที่ถูกต้องคือ พิจารณาว่าผลจำลองของแต่ละโปรแกรมอยู่ใกล้ค่าทางทฤษฎีเดียวกันหรือไม่ เมื่อเทียบกับความคลาดเคลื่อนมาตรฐานของการจำลอง (Monte Carlo standard error: MC s.e.) ทั้งนี้ คำว่า สไลด์บรรยาย (ไฟล์ PDF) ในบทนี้หมายถึงเอกสาร `627 Chap 2.pdf`

# %% [markdown]
# ## ขอบเขตของ notebook
#
# notebook นี้ครอบคลุมหัวข้อของการบรรยายทั้ง 4 ส่วน ได้แก่ ตัวสร้างเลขสุ่มเทียม การแจกแจงของค่าเฉลี่ยตัวอย่าง การจำลองสำหรับการถดถอย และการจำลองเมื่อมีตัวแปรอธิบายภายใน โดยเพิ่มการประมาณค่าด้วยตัวแปรเครื่องมือ (instrumental variable: IV) ซึ่งสไลด์บรรยาย (ไฟล์ PDF) หน้า 30 กล่าวถึงแต่ไม่ได้แสดงผล ส่วนกำลังของการทดสอบ (test power) และการเปลี่ยนการแจกแจงของค่าคลาดเคลื่อน ซึ่งการบรรยายกำหนดเป็นการบ้าน อยู่ในแบบฝึกหัดท้ายบท ทั้งนี้ คำสั่งของ Stata ที่บันทึกกราฟหรือผลจำลองลงไฟล์ (`graph save`, `graph export`, `saving()`) ไม่มีใน notebook เนื่องจากผลแสดงบนหน้าจอโดยตรง

# %% [markdown]
# ## วิธีใช้งานบน Google Colab
#
# กดปุ่ม Open In Colab แล้วรันเซลล์ตามลำดับจากบนลงล่าง หรือเลือก Run all จากเมนู Runtime แพ็กเกจที่ใช้ทั้งหมดมีอยู่ใน Colab แล้ว จึงไม่ต้องติดตั้งเพิ่ม และบทนี้ไม่ต้องดาวน์โหลดข้อมูล หากเซลล์ใดแจ้งว่าไม่พบตัวแปร ให้กลับไปรันเซลล์ก่อนหน้าให้ครบก่อน

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

SEED = 10101                      # seed เดียวกับ do-file ของบท

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)


def compare_with_theory(draws, theory):
    """เทียบค่าเฉลี่ยและส่วนเบี่ยงเบนมาตรฐานของค่าสุ่มกับค่าทางทฤษฎี
    draws:  dict ชื่อตัวแปร -> ค่าสุ่ม
    theory: dict ชื่อตัวแปร -> (ค่าเฉลี่ย, ส่วนเบี่ยงเบนมาตรฐาน) ทางทฤษฎี
    """
    rows = {}
    for name, values in draws.items():
        values = np.asarray(values, dtype=float)
        mean_th, sd_th = theory[name]
        mcse = sd_th / np.sqrt(values.size)          # ความคลาดเคลื่อนมาตรฐานของค่าเฉลี่ยจำลอง
        rows[name] = {
            "Obs": values.size,
            "Mean": values.mean(),
            "Theory mean": mean_th,
            "MC s.e.": mcse,
            "Diff/s.e.": (values.mean() - mean_th) / mcse,
            "Std. dev.": values.std(ddof=1),         # ตัวหาร n - 1 เช่นเดียวกับ Stata
            "Theory s.d.": sd_th,
            "Min": values.min(),
            "Max": values.max(),
        }
    return pd.DataFrame(rows).T.astype({"Obs": int})

# %% [markdown]
# ## หลักการของการจำลองแบบมอนติคาร์โล
#
# การจำลองแบบมอนติคาร์โลประมาณคุณสมบัติของค่าสถิติด้วยการทำซ้ำจำนวนมาก ขั้นตอนประกอบด้วยการกำหนด DGP การสุ่มข้อมูล 1 ชุดจาก DGP การคำนวณค่าสถิติที่สนใจ และการทำขั้นตอนดังกล่าวซ้ำ $S$ รอบ ค่าสถิติจาก $S$ รอบจึงแสดงการแจกแจงของการสุ่มตัวอย่าง (sampling distribution) ของค่าสถิตินั้นโดยประมาณ
#
# ผลจำลองเองมีความคลาดเคลื่อน เนื่องจากจำนวนรอบมีจำกัด หาก $\hat\theta_s$ คือค่าประมาณจากรอบที่ $s$ ค่าเฉลี่ยจากการจำลองและความคลาดเคลื่อนมาตรฐานคือ
#
# $$\bar\theta = \frac{1}{S}\sum_{s=1}^{S}\hat\theta_s, \qquad \text{MC s.e.}(\bar\theta) = \frac{\text{s.d.}(\hat\theta_s)}{\sqrt{S}}$$
#
# สำหรับอัตราการปฏิเสธสมมติฐาน ซึ่งเป็นสัดส่วน $p$ ความคลาดเคลื่อนมาตรฐานคือ $\sqrt{p(1-p)/S}$ เมื่อ $p$ เท่ากับ 0.05 และ $S$ เท่ากับ 1,000 ค่านี้เท่ากับ 0.0069 หากอัตราที่แท้จริงเท่ากับ 0.05 อัตราการปฏิเสธจากการจำลองจะอยู่ในช่วง 0.036 ถึง 0.064 ด้วยความน่าจะเป็นประมาณร้อยละ 95 ค่าที่อยู่ในช่วงนี้จึงยังสอดคล้องกับค่า 0.05
#
# ตารางผลใน notebook แสดงค่าจำลอง ค่าทางทฤษฎี และ MC s.e. ไว้ด้วยกัน ผลต่างที่ไม่เกินประมาณ 2 เท่าของ MC s.e. เกิดขึ้นได้ตามปกติจากการสุ่ม อย่างไรก็ตาม เมื่อเปรียบเทียบหลายค่าพร้อมกัน บางค่าอาจเกินเกณฑ์นี้ได้โดยบังเอิญ ส่วนเบี่ยงเบนมาตรฐานทุกค่าใช้ตัวหาร $n-1$ เช่นเดียวกับ Stata
#
# ตัวเลขที่อ้างในคำอธิบายได้จาก seed ที่กำหนดในแต่ละเซลล์ หากเปลี่ยน seed ตัวเลขจากการจำลองจะเปลี่ยนไปในระดับของ MC s.e. แต่ขนาดและทิศทางของผลหลักยังคงใกล้เคียงเดิม

# %% [markdown]
# ## 1. ตัวสร้างเลขสุ่มเทียมและการแจกแจง Uniform(0,1)
#
# ### 1.1 แนวคิดและข้อสมมติ
#
# คอมพิวเตอร์สร้างเลขสุ่มด้วยขั้นตอนวิธีที่กำหนดผลไว้แน่นอน จึงเรียกว่าเลขสุ่มเทียม (pseudorandom number) ค่าเริ่มต้นของขั้นตอนวิธีเรียกว่า seed โดย seed เดียวกันให้ลำดับตัวเลขเดียวกันทุกครั้ง การแจกแจงพื้นฐานคือ Uniform(0,1) ซึ่งใช้สร้างค่าสุ่มจากการแจกแจงอื่นได้ เช่น หาก $U \sim \text{Uniform}(0,1)$ และ $F$ เป็นฟังก์ชันการแจกแจงสะสม แล้ว $F^{-1}(U)$ มีการแจกแจงแบบ $F$
#
# ค่าทางทฤษฎีของ $X \sim \text{Uniform}(0,1)$ คือ
#
# $$E(X) = \frac{1}{2}, \qquad \text{s.d.}(X) = \frac{1}{\sqrt{12}} \approx 0.2887$$
#
# การจำลองต้องการค่าสุ่มที่เป็นอิสระต่อกันและมีการแจกแจงเดียวกัน (independent and identically distributed: i.i.d.) ข้อสมมตินี้จำเป็น เนื่องจากสูตรของ MC s.e. และการเทียบกับค่าทางทฤษฎีอาศัยความเป็นอิสระของค่าสุ่มแต่ละค่า การตรวจจึงมี 2 ส่วน คือการแจกแจงของค่าสุ่ม และสหสัมพันธ์ระหว่างค่าสุ่มกับค่าก่อนหน้า
#
# | Stata | Python |
# |---|---|
# | `set seed 10101` | `rng = np.random.default_rng(10101)` |
# | `runiform()` | `rng.uniform()` |
# | `summarize x` | `x.mean()`, `x.std(ddof=1)`, `x.min()`, `x.max()` |
# | `histogram x, start(0) width(0.1)` | `ax.hist(x, bins=np.arange(0, 1.01, 0.1), density=True)` |
# | `pwcorr x L1.x L2.x L3.x, star(0.01)` | `DataFrame.corr()` กับตัวแปรที่เลื่อนด้วย `shift()` |
# | `ac x` | คำนวณจากสูตรอัตสหสัมพันธ์และแถบความเชื่อมั่นของ Bartlett |

# %% [markdown]
# ### 1.2 ผลของการกำหนด seed
#
# เซลล์ต่อไปนี้สุ่มค่า 1 ค่า จากนั้นกำหนด seed เดิมอีกครั้งแล้วสุ่มใหม่

# %%
rng = np.random.default_rng(SEED)
u_first = rng.uniform()
rng = np.random.default_rng(SEED)
u_again = rng.uniform()
u_next = rng.uniform()

print(f"First draw, seed {SEED}:          {u_first:.7f}")
print(f"First draw after seed is reset:  {u_again:.7f}")
print(f"Second draw, seed not reset:     {u_next:.7f}")

# %% [markdown]
# ค่าที่ 1 และค่าที่ 2 เท่ากัน เนื่องจากเริ่มจาก seed เดียวกัน ส่วนค่าที่ 3 ต่างออกไป เพราะเป็นค่าถัดไปในลำดับเดิม ดังนั้น จึงควรกำหนด seed เพียงครั้งเดียวก่อนเริ่มการจำลองแต่ละชุด หากกำหนด seed ซ้ำในทุกรอบ ข้อมูลทุกรอบจะเหมือนกันและผลจำลองจะไม่มีความหมาย
#
# ### 1.3 การแจกแจงของค่าสุ่ม 10,000 ค่า
#
# เซลล์ต่อไปนี้สุ่มค่า 10,000 ค่าจาก Uniform(0,1) แสดงค่า 20 ค่าแรก และเปรียบเทียบค่าเฉลี่ย ส่วนเบี่ยงเบนมาตรฐาน และฮิสโทแกรมกับค่าทางทฤษฎี

# %%
N_UNIFORM = 10_000

rng = np.random.default_rng(SEED)
x = rng.uniform(size=N_UNIFORM)

print("First 20 draws")
print(x[:20].reshape(4, 5).round(7))
print()
table_uniform = compare_with_theory({"x": x}, {"x": (0.5, 1 / np.sqrt(12))})
print(table_uniform.round(4).to_string())

fig, ax = plt.subplots(figsize=(6, 3.8))
ax.hist(x, bins=np.arange(0, 1.01, 0.1), density=True, color="0.65", edgecolor="white")
ax.axhline(1, color="black", linewidth=1.5, label="Uniform(0,1) density")
ax.set(title="10,000 draws from Uniform(0,1)", xlabel="x", ylabel="Density")
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()

# %% [markdown]
# คอลัมน์ `Diff/s.e.` คือผลต่างระหว่างค่าเฉลี่ยจำลองกับค่าทางทฤษฎี หารด้วย MC s.e. ค่าเฉลี่ยของ `x` เท่ากับ 0.4998 ต่างจาก 0.5 น้อยกว่า 1 เท่าของ MC s.e. ซึ่งเท่ากับ 0.0029 ส่วนเบี่ยงเบนมาตรฐานเท่ากับ 0.2895 ใกล้เคียงกับค่าทางทฤษฎี 0.2887 และความสูงของแท่งในฮิสโทแกรมใกล้เคียงกับ 1 ทุกช่วง ผลเหล่านี้จึงสอดคล้องกับการแจกแจง Uniform(0,1) ทั้งนี้ ผลของ Stata ในสไลด์บรรยาย (ไฟล์ PDF) หน้า 5 มีค่าเฉลี่ย 0.4997 และส่วนเบี่ยงเบนมาตรฐาน 0.2885
#
# ### 1.4 ความเป็นอิสระของค่าสุ่ม
#
# หากค่าสุ่มเป็นอิสระต่อกัน อัตสหสัมพันธ์ (autocorrelation) ทุกลำดับในประชากรเท่ากับ 0 และค่าที่คำนวณจากตัวอย่างขนาด $n$ มี standard error ประมาณ $1/\sqrt{n}$ ซึ่งเท่ากับ 0.01 เมื่อ $n$ เท่ากับ 10,000

# %%
s = pd.Series(x)
lagged = pd.DataFrame({"x": s, "L1.x": s.shift(1), "L2.x": s.shift(2), "L3.x": s.shift(3)})

print("Pairwise correlations (pwcorr)")
print(lagged.corr().round(4).to_string())

rows = []
for lag in (1, 2, 3):
    pair = lagged[["x", f"L{lag}.x"]].dropna()
    r, p = stats.pearsonr(pair["x"], pair[f"L{lag}.x"])
    rows.append({"lag": lag, "r": r, "Theory": 0.0, "s.e. under independence": 1 / np.sqrt(len(pair)), "p-value": p})
print()
print(pd.DataFrame(rows).set_index("lag").round(4).to_string())

# %%
N_LAGS = 40

xd = x - x.mean()
acf = np.array([(xd[k:] * xd[:-k]).sum() for k in range(1, N_LAGS + 1)]) / (xd**2).sum()
# แถบความเชื่อมั่น 95% ตามสูตรของ Bartlett: Var(r_k) = (1 + 2*(r_1^2 + ... + r_{k-1}^2)) / n
var_acf = (1 + 2 * np.concatenate([[0], np.cumsum(acf[:-1] ** 2)])) / len(x)
half_width = stats.norm.ppf(0.975) * np.sqrt(var_acf)
outside = int((np.abs(acf) > half_width).sum())
print(f"Lags outside the 95% band: {outside} of {N_LAGS} (expected under independence: about {0.05 * N_LAGS:.0f})")

lags = np.arange(1, N_LAGS + 1)
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.fill_between(lags, -half_width, half_width, color="0.85", label="95% band (Bartlett)")
ax.vlines(lags, 0, acf, color="0.3")
ax.plot(lags, acf, "o", color="black", markersize=4)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_ylim(-0.035, 0.035)
ax.set(title="Autocorrelations of x", xlabel="Lag", ylabel="Autocorrelation")
ax.legend(loc="upper right")
plt.tight_layout()
plt.show()

# %% [markdown]
# อัตสหสัมพันธ์ 3 ลำดับแรกมีค่าไม่เกิน 0.02 และ p-value ทั้ง 3 ค่าสูงกว่า 0.01 ซึ่งเป็นระดับนัยสำคัญที่ใช้ใน `pwcorr` ของการบรรยาย จึงไม่พบหลักฐานของสหสัมพันธ์เชิงเส้นระหว่างค่าสุ่มที่อยู่ติดกัน ส่วนกราฟแสดงอัตสหสัมพันธ์ 40 ลำดับพร้อมแถบความเชื่อมั่นร้อยละ 95 โดยมี 2 ลำดับที่อยู่นอกแถบ จำนวนนี้เท่ากับจำนวนที่คาดไว้เมื่อค่าสุ่มเป็นอิสระต่อกัน เนื่องจากร้อยละ 5 ของ 40 ลำดับเท่ากับ 2 ลำดับ
#
# ข้อจำกัดของการตรวจนี้มี 2 ประการ ประการที่หนึ่งคือ การไม่ปฏิเสธสมมติฐานหลักไม่ได้พิสูจน์ว่าค่าสุ่มเป็นอิสระต่อกัน ประการที่สองคือ อัตสหสัมพันธ์วัดเฉพาะความสัมพันธ์เชิงเส้น ค่าสุ่มที่ไม่มีอัตสหสัมพันธ์จึงอาจสัมพันธ์กันในรูปแบบอื่นได้ ข้อผิดพลาดที่พบบ่อยในการอ่านกราฟคือ การสรุปว่ามีความสัมพันธ์จากค่าที่อยู่นอกแถบเพียง 1 หรือ 2 ลำดับ

# %% [markdown]
# ## 2. การสุ่มจากการแจกแจงต่อเนื่อง
#
# ### 2.1 แนวคิดและข้อสมมติ
#
# การจำลองเพื่อศึกษาตัวประมาณค่าที่ใช้ทั่วไป เช่น OLS และ IV มักใช้ค่าสุ่มจากการแจกแจงสม่ำเสมอและการแจกแจงปกติเป็นหลัก ส่วนการแจกแจง t, χ² และ F มีความสำคัญ เนื่องจากเป็นการแจกแจงของค่าสถิติทดสอบ การแจกแจงทั้ง 3 ชนิดสร้างจากการแจกแจงปกติได้ดังนี้
#
# $$\chi^2(k) = \sum_{j=1}^{k} Z_j^2, \qquad t(k) = \frac{Z}{\sqrt{\chi^2(k)/k}}, \qquad F(k_1,k_2) = \frac{\chi^2(k_1)/k_1}{\chi^2(k_2)/k_2}$$
#
# โดย $Z$ และ $Z_j$ มีการแจกแจง $N(0,1)$ นิยามเหล่านี้อาศัยข้อสมมติ 2 ข้อ ข้อที่ 1 คือ $Z_1,\dots,Z_k$ เป็นอิสระต่อกัน ผลรวมของกำลังสองจึงมีการแจกแจง $\chi^2(k)$ ข้อที่ 2 คือ ตัวแปรในตัวตั้งและตัวหารเป็นอิสระต่อกัน อัตราส่วนจึงมีการแจกแจง t หรือ F หากใช้ค่าสุ่มชุดเดียวกันทั้งในตัวตั้งและตัวหาร อัตราส่วนที่ได้จะไม่มีการแจกแจง t หรือ F
#
# | Stata | Python |
# |---|---|
# | `rnormal()` | `rng.normal(size=n)` |
# | `rnormal(5,2)` | `rng.normal(5, 2, size=n)` |
# | `rt(10)` | `rng.standard_t(10, size=n)` |
# | `rchi2(10)` | `rng.chisquare(10, size=n)` |
# | `tabstat ..., stat(mean sd skew kurt min p50 max)` | `mean()`, `std(ddof=1)`, `stats.skew`, `stats.kurtosis(fisher=False)`, `median()` |
#
# ค่าความโด่ง (kurtosis) ของ Stata มีค่าเท่ากับ 3 สำหรับการแจกแจงปกติ ส่วน `stats.kurtosis` ของ SciPy รายงานค่าที่หักด้วย 3 แล้วโดยปริยาย จึงต้องระบุ `fisher=False` เพื่อให้ได้นิยามเดียวกัน
#
# ### 2.2 การแจกแจงสม่ำเสมอและการแจกแจงปกติ
#
# เซลล์ต่อไปนี้สุ่มค่า 1,000 ค่าจากการแจกแจง 3 แบบ และคำนวณสถิติสรุปเพื่อเทียบกับค่าทางทฤษฎี ขนาดตัวอย่างเป็นไปตาม do-file ของบท คือ 1,000 ค่าในหัวข้อนี้ และ 2,000 ค่าในหัวข้อ 2.3, 3.2 และ 3.3 ส่วนสไลด์ HTML ของบทรวมตัวอย่างคำสั่งสร้างตัวแปรจากการแจกแจง 5 ชนิด (สม่ำเสมอ, ปกติ, t, χ² และปัวซอง) ไว้ในชุดข้อมูลเดียวที่มี 10,000 ค่าสังเกต

# %%
N_NORMAL = 1_000

rng = np.random.default_rng(SEED)
draws = pd.DataFrame({
    "uniform": rng.uniform(size=N_NORMAL),
    "stnormal": rng.normal(size=N_NORMAL),
    "norm5and2": rng.normal(5, 2, size=N_NORMAL),       # อาร์กิวเมนต์ที่ 2 คือส่วนเบี่ยงเบนมาตรฐาน
})

tabstat = pd.DataFrame({
    "mean": draws.mean(),
    "sd": draws.std(ddof=1),
    "skewness": draws.apply(stats.skew),
    "kurtosis": draws.apply(lambda v: stats.kurtosis(v, fisher=False)),   # การแจกแจงปกติมีค่า 3
    "min": draws.min(),
    "p50": draws.median(),
    "max": draws.max(),
})
print("Simulated (tabstat)")
print(tabstat.round(4).to_string())

theory = pd.DataFrame(
    {"mean": [0.5, 0, 5], "sd": [1 / np.sqrt(12), 1, 2], "skewness": [0, 0, 0], "kurtosis": [1.8, 3, 3], "p50": [0.5, 0, 5]},
    index=draws.columns,
)
print("\nTheoretical values")
print(theory.round(4).to_string())

mc_se = pd.DataFrame({"mean": theory["sd"] / np.sqrt(N_NORMAL),
                      "sd": theory["sd"] * np.sqrt((theory["kurtosis"] - 1) / (4 * N_NORMAL))})
print("\nMonte Carlo standard errors")
print(mc_se.round(4).to_string())

# %% [markdown]
# ตารางที่ 1 แสดงสถิติของค่าสุ่ม 1,000 ค่า โดย `p50` คือมัธยฐาน ตารางที่ 2 แสดงค่าทางทฤษฎี และตารางที่ 3 แสดง MC s.e. ของค่าเฉลี่ยและส่วนเบี่ยงเบนมาตรฐาน ค่าเฉลี่ยและส่วนเบี่ยงเบนมาตรฐานของตัวแปรทั้ง 3 ตัวต่างจากค่าทางทฤษฎีไม่เกิน 2 เท่าของ MC s.e. เช่น `norm5and2` มีค่าเฉลี่ย 4.9914 และส่วนเบี่ยงเบนมาตรฐาน 2.0647 เทียบกับค่าทางทฤษฎี 5 และ 2 ค่าความเบ้ (skewness) ของตัวแปรทั้ง 3 ตัวใกล้ 0 เนื่องจากการแจกแจงทั้ง 3 ชนิดมีรูปสมมาตร ส่วนความโด่งของการแจกแจงสม่ำเสมออยู่ใกล้ 1.8 ซึ่งต่ำกว่าค่า 3 ของการแจกแจงปกติ โดยการแจกแจงสม่ำเสมอมีค่าความโด่งทางทฤษฎีเท่ากับ 1.8
#
# ข้อผิดพลาดที่พบบ่อยคือ การใส่ความแปรปรวนแทนส่วนเบี่ยงเบนมาตรฐาน อาร์กิวเมนต์ที่ 2 ของทั้ง `rnormal()` และ `rng.normal()` คือส่วนเบี่ยงเบนมาตรฐาน ดังนั้น `rng.normal(5, 2)` จึงมีความแปรปรวนเท่ากับ 4
#
# ### 2.3 การแจกแจง t, χ² และ F
#
# เซลล์ต่อไปนี้สุ่มค่า 2,000 ค่าจาก t(10) และ χ²(10) ส่วน F(10,5) สร้างจากอัตราส่วนของตัวแปรไคสแควร์ 2 ตัวที่เป็นอิสระต่อกัน

# %%
N_DRAWS = 2_000

rng = np.random.default_rng(SEED)
xt = rng.standard_t(10, size=N_DRAWS)
xc = rng.chisquare(10, size=N_DRAWS)
xfn = rng.chisquare(10, size=N_DRAWS) / 10      # ตัวตั้งของ F(10,5)
xfd = rng.chisquare(5, size=N_DRAWS) / 5        # ตัวหารของ F(10,5)
xf = xfn / xfd

continuous_theory = {
    "xt": (stats.t.mean(10), stats.t.std(10)),
    "xc": (stats.chi2.mean(10), stats.chi2.std(10)),
    "xf": (stats.f.mean(10, 5), stats.f.std(10, 5)),
}
print(compare_with_theory({"xt": xt, "xc": xc, "xf": xf}, continuous_theory).round(4).to_string())

# %% [markdown]
# ค่าเฉลี่ยของ `xt`, `xc` และ `xf` อยู่ใกล้ค่าทางทฤษฎี 0, 10 และ 1.6667 ตามลำดับ โดยผลต่างไม่เกิน 2 เท่าของ MC s.e. ทั้ง 3 ตัวแปร ค่าเฉลี่ยทางทฤษฎีของ $F(10,5)$ มาจากสูตร $k_2/(k_2-2)$ ซึ่งเท่ากับ 5/3
#
# ส่วนเบี่ยงเบนมาตรฐานของ `xf` เท่ากับ 2.1112 ขณะที่ค่าทางทฤษฎีเท่ากับ 2.6874 ผลต่างนี้มากกว่าตัวแปรอื่น เนื่องจากโมเมนต์ที่ 4 ของ $F(k_1,k_2)$ มีค่าจำกัดเมื่อ $k_2$ มากกว่า 8 เท่านั้น สำหรับ $F(10,5)$ ความแปรปรวนของตัวอย่างจึงขึ้นกับค่าสุดโต่งเพียงไม่กี่ค่า และลู่เข้าสู่ค่าทางทฤษฎีช้า ในตัวอย่างนี้ ค่าสูงสุดของ `xf` เท่ากับ 32.80 ขณะที่ค่าเฉลี่ยเท่ากับ 1.68 ผลของ Stata ในสไลด์บรรยาย (ไฟล์ PDF) หน้า 8 มีลักษณะเดียวกัน โดยส่วนเบี่ยงเบนมาตรฐานของ `xf` เท่ากับ 2.3394 และค่าสูงสุดเท่ากับ 45.03 ดังนั้น เมื่อการแจกแจงมีหางหนา ผู้วิจัยควรเพิ่มจำนวนค่าสุ่ม และควรรายงานมัธยฐานหรือควอนไทล์ประกอบ

# %% [markdown]
# ## 3. การสุ่มจากการแจกแจงไม่ต่อเนื่อง
#
# ### 3.1 แนวคิดและข้อสมมติ
#
# ข้อมูลจำนวนนับพบบ่อยในเศรษฐมิติจุลภาค เช่น จำนวนครั้งที่พบแพทย์ การแจกแจงทวินาม (binomial) อธิบายจำนวนครั้งที่สำเร็จจากการทดลอง $n$ ครั้งที่เป็นอิสระต่อกัน โดยแต่ละครั้งมีความน่าจะเป็นที่จะสำเร็จเท่ากับ $p$ จึงมีค่าเฉลี่ย $np$ และความแปรปรวน $np(1-p)$ ส่วนการแจกแจงปัวซอง (Poisson) มีค่าเฉลี่ยเท่ากับความแปรปรวน
#
# $$E(Y\mid\mu) = \text{Var}(Y\mid\mu) = \mu$$
#
# หากค่าเฉลี่ยของแต่ละหน่วยมีความแตกต่างที่สังเกตไม่ได้ในรูป $\mu\nu$ โดย $\nu$ มีการแจกแจงแกมมาซึ่งมีค่าเฉลี่ย 1 และความแปรปรวน $\alpha$ แล้ว $Y$ มีการแจกแจง negative binomial และมีความแปรปรวนมากกว่าค่าเฉลี่ย (overdispersion)
#
# $$E(Y\mid\mu) = \mu, \qquad \text{Var}(Y\mid\mu) = \mu + \alpha\mu^2$$
#
# ข้อสมมติสำคัญคือ $\nu$ เป็นอิสระจาก $\mu$ และมีค่าเฉลี่ยเท่ากับ 1 ซึ่งทำให้ความแตกต่างดังกล่าวเปลี่ยนความแปรปรวนโดยไม่เปลี่ยนค่าเฉลี่ย ในตัวอย่างนี้ $\nu$ มาจาก Gamma(1,1) ดังนั้น $\alpha$ เท่ากับ 1 ทั้งนี้ สำหรับตัวแปร `xbin`, `xp1` และ `xp2` แต่ละตัว ค่าสุ่มของแต่ละหน่วยเป็นอิสระจากค่าสุ่มของหน่วยอื่น แต่แต่ละหน่วยมีพารามิเตอร์ต่างกัน เมื่อพิจารณาแบบมีเงื่อนไขบนพารามิเตอร์ ค่าสุ่มจึงไม่ได้มีการแจกแจงเดียวกัน
#
# | Stata | Python |
# |---|---|
# | `ceil(10*runiform())` | `np.ceil(10 * rng.uniform(size=n))` |
# | `rbinomial(trials, p1)` | `rng.binomial(trials, p1)` |
# | `rgamma(1,1)` | `rng.gamma(shape=1, scale=1, size=n)` |
# | `rpoisson(5)` | `rng.poisson(5, size=n)` |
# | `rpoisson(xb)` | `rng.poisson(xb)` |
#
# ### 3.2 การแจกแจงทวินาม
#
# ความน่าจะเป็น `p1` และจำนวนครั้ง `trials` เป็นค่าสุ่มที่เป็นอิสระต่อกัน ค่าเฉลี่ยของ `xbin` ในทฤษฎีจึงเท่ากับ $E(n)E(p) = 5.5 \times 0.5 = 2.75$ และความแปรปรวนคำนวณจากกฎความแปรปรวนรวม (law of total variance) ซึ่งแยกความแปรปรวนเป็นค่าเฉลี่ยของความแปรปรวนแบบมีเงื่อนไข และความแปรปรวนของค่าเฉลี่ยแบบมีเงื่อนไข
#
# $$\text{Var}(Y) = E[np(1-p)] + \text{Var}(np)$$

# %%
rng = np.random.default_rng(SEED)
p1 = rng.uniform(size=N_DRAWS)
trials = np.ceil(10 * rng.uniform(size=N_DRAWS)).astype(int)    # จำนวนครั้งของการทดลอง 1 ถึง 10
xbin = rng.binomial(trials, p1)

# E(n) = 5.5, E(n^2) = 38.5, E(p) = 1/2, E(p^2) = 1/3
var_xbin = 5.5 * (1 / 2 - 1 / 3) + (38.5 * (1 / 3) - (5.5 * 0.5) ** 2)
binomial_theory = {"p1": (0.5, 1 / np.sqrt(12)), "trials": (5.5, np.sqrt(38.5 - 5.5**2)), "xbin": (2.75, np.sqrt(var_xbin))}
print(compare_with_theory({"p1": p1, "trials": trials, "xbin": xbin}, binomial_theory).round(4).to_string())

# %% [markdown]
# ค่าเฉลี่ยของ `p1` และ `trials` เท่ากับ 0.5034 และ 5.5605 ซึ่งต่างจากค่าทางทฤษฎี 0.5 และ 5.5 ไม่เกิน 1 เท่าของ MC s.e. ค่าเฉลี่ยของ `xbin` เท่ากับ 2.75 ตรงกับค่าทางทฤษฎี ซึ่งเป็นเหตุบังเอิญของ seed นี้ และส่วนเบี่ยงเบนมาตรฐานเท่ากับ 2.4722 เทียบกับค่าทางทฤษฎี 2.4875 เมื่อแยกความแปรปรวนทางทฤษฎี 6.19 ตามสูตรข้างต้น ส่วน $E[np(1-p)]$ เท่ากับ 0.92 และส่วน $\text{Var}(np)$ เท่ากับ 5.27 ความแปรปรวนส่วนใหญ่จึงมาจากความแตกต่างของพารามิเตอร์ระหว่างหน่วย ทั้งนี้ ผลของ Stata ในสไลด์บรรยาย (ไฟล์ PDF) หน้า 9 มีค่าเฉลี่ย 2.7335
#
# ### 3.3 การแจกแจงปัวซองและ negative binomial
#
# เซลล์ต่อไปนี้สร้างตัวแปรจำนวนนับ 3 ตัวที่มีค่าเฉลี่ยทางทฤษฎีเท่ากับ 5 แต่มีความแปรปรวนต่างกัน

# %%
rng = np.random.default_rng(SEED)
xb = 4 + 2 * rng.uniform(size=N_DRAWS)
xg = rng.gamma(shape=1, scale=1, size=N_DRAWS)   # ค่าเฉลี่ย 1 ความแปรปรวน 1
xbh = xb * xg
xp = rng.poisson(5, size=N_DRAWS)
xp1 = rng.poisson(xb)
xp2 = rng.poisson(xbh)

var_xb = 2**2 / 12
var_xbh = (5**2 + var_xb) * 2 - 5**2             # E(xb^2)E(xg^2) - [E(xb)E(xg)]^2
count_theory = {
    "xg": (1, 1),
    "xb": (5, np.sqrt(var_xb)),
    "xp": (5, np.sqrt(5)),
    "xp1": (5, np.sqrt(5 + var_xb)),
    "xp2": (5, np.sqrt(5 + var_xbh)),
}
count_draws = {"xg": xg, "xb": xb, "xp": xp, "xp1": xp1, "xp2": xp2}
print(compare_with_theory(count_draws, count_theory).round(4).to_string())

ratio = pd.DataFrame({
    "Var/Mean": {k: count_draws[k].var(ddof=1) / count_draws[k].mean() for k in ("xp", "xp1", "xp2")},
    "Theory": {k: count_theory[k][1] ** 2 / count_theory[k][0] for k in ("xp", "xp1", "xp2")},
})
print("\nVariance-to-mean ratio")
print(ratio.round(3).to_string())

# %% [markdown]
# ตัวแปรจำนวนนับทั้ง 3 ตัวมีค่าเฉลี่ยใกล้ 5 แต่มีการกระจายต่างกัน อัตราส่วนความแปรปรวนต่อค่าเฉลี่ยของ `xp` เท่ากับ 1.060 ใกล้เคียงกับค่า 1 ตามทฤษฎี ส่วนอัตราส่วนของ `xp1` เท่ากับ 1.078 ใกล้เคียงกับค่าทางทฤษฎี 1.067 ซึ่งสูงกว่า 1 เล็กน้อย เนื่องจากค่าเฉลี่ยของแต่ละหน่วยแตกต่างกันในช่วงแคบระหว่าง 4 ถึง 6 สำหรับ `xp2` อัตราส่วนเท่ากับ 6.205 เทียบกับค่าทางทฤษฎี 6.133 ผลนี้แสดงให้เห็นว่าความแตกต่างที่สังเกตไม่ได้เพิ่มความแปรปรวนของจำนวนนับอย่างชัดเจน แม้ค่าเฉลี่ยไม่เปลี่ยน ทั้งนี้ ค่าเฉลี่ยของ `xg` และ `xb` เท่ากับ 1.0285 และ 5.0068 ซึ่งใกล้เคียงกับค่าทางทฤษฎี 1 และ 5
#
# ในทางเศรษฐศาสตร์ บุคคลที่มีลักษณะที่สังเกตได้เหมือนกันอาจมีสุขภาพหรือความชอบต่างกัน จำนวนครั้งที่ใช้บริการสุขภาพจึงมักกระจายมากกว่าที่แบบจำลองปัวซองกำหนด หากใช้ standard error ที่อาศัยข้อสมมติว่าความแปรปรวนเท่ากับค่าเฉลี่ยกับข้อมูลลักษณะนี้ standard error มักต่ำกว่าความเป็นจริง ข้อผิดพลาดที่พบบ่อยคือ การสรุปว่าข้อมูลมาจาก negative binomial จากอัตราส่วนที่สูงกว่า 1 เพียงอย่างเดียว เนื่องจากค่าเฉลี่ยที่ต่างกันตามตัวแปรอธิบายก็ทำให้อัตราส่วนนี้สูงกว่า 1 ได้ ดังที่เห็นจาก `xp1`
#
# ### 3.4 ฮิสโทแกรมและ kernel density
#
# kernel density เป็นวิธีประมาณฟังก์ชันความหนาแน่นโดยไม่กำหนดรูปแบบการแจกแจงล่วงหน้า วิธีนี้ถ่วงน้ำหนักค่าสังเกตตามระยะห่างจากจุดที่ประมาณ โดย bandwidth กำหนดความเรียบของเส้น หาก bandwidth กว้าง เส้นจะเรียบขึ้น แต่รายละเอียดของการแจกแจงลดลง
#
# กราฟต่อไปนี้แสดงฮิสโทแกรมและค่าประมาณ kernel density ของ `xc` และ `xp` พร้อมค่าทางทฤษฎี โดย `kdensity` ของ Stata ใช้ Epanechnikov kernel เป็นค่าเริ่มต้น ส่วน `gaussian_kde` ของ SciPy ใช้ Gaussian kernel เส้นที่ได้จึงต่างกันเล็กน้อย

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

grid = np.linspace(xc.min(), xc.max(), 300)
axes[0].hist(xc, bins=np.arange(np.floor(xc.min()), np.ceil(xc.max()) + 1), density=True, color="0.75", edgecolor="white")
axes[0].plot(grid, stats.gaussian_kde(xc)(grid), color="black", linewidth=2, label="Kernel density")
axes[0].plot(grid, stats.chi2.pdf(grid, 10), color="tab:red", linestyle="--", label="chi2(10) density")
axes[0].set(title="Draws from chi-squared(10)", xlabel="xc", ylabel="Density")
axes[0].legend()

counts = np.arange(0, xp.max() + 1)
axes[1].hist(xp, bins=np.arange(-0.5, xp.max() + 1), density=True, color="0.75", edgecolor="white")
grid = np.linspace(0, xp.max(), 300)
kde_xp = stats.gaussian_kde(xp, bw_method=1 / xp.std(ddof=1))      # bandwidth 1 หน่วย
axes[1].plot(grid, kde_xp(grid), color="black", linewidth=2, label="Kernel density")
axes[1].plot(counts, stats.poisson.pmf(counts, 5), "o", color="tab:red", markersize=5, label="Poisson(5) probability")
axes[1].set(title="Draws from Poisson(5)", xlabel="xp", ylabel="Density")
axes[1].legend()

fig.suptitle("Random-number generation examples")
plt.tight_layout()
plt.show()

# %% [markdown]
# การแจกแจง χ²(10) เบ้ขวา และเส้น kernel density อยู่ใกล้ความหนาแน่นทางทฤษฎี สำหรับ `xp` จุดในกราฟคือความน่าจะเป็นของ Poisson(5) ที่จำนวนเต็มแต่ละค่า เส้น kernel density ของตัวแปรจำนวนนับเป็นเพียงเส้นช่วยให้เห็นรูปร่าง มิใช่ความหนาแน่นที่แท้จริง เนื่องจากตัวแปรปัวซองมีค่าเฉพาะจำนวนเต็ม

# %% [markdown]
# ## 4. การแจกแจงของค่าเฉลี่ยตัวอย่างและทฤษฎีบทลิมิตเข้าสู่ส่วนกลาง
#
# ### 4.1 แนวคิดและข้อสมมติ
#
# ทฤษฎีบทลิมิตเข้าสู่ส่วนกลาง (central limit theorem: CLT) เป็นพื้นฐานของการอนุมานทางสถิติ เนื่องจากตัวประมาณค่าจำนวนมาก รวมทั้ง OLS เขียนเป็นฟังก์ชันของค่าเฉลี่ยของตัวแปรสุ่มได้ หาก $X_1,\dots,X_N$ เป็น i.i.d. มีค่าเฉลี่ย $\mu$ และความแปรปรวน $\sigma^2$ ที่มีค่าจำกัด แล้วเมื่อ $N$ เพิ่มขึ้นอย่างไม่จำกัด
#
# $$\sqrt{N}\,\frac{\bar X_N - \mu}{\sigma} \xrightarrow{d} N(0,1)$$
#
# เมื่อ $N$ มีขนาดใหญ่เพียงพอ ค่าเฉลี่ยตัวอย่างจึงมีการแจกแจงประมาณ $N(\mu, \sigma^2/N)$ ข้อสมมติเรื่องความแปรปรวนจำกัดจำเป็นต่อผลนี้ ส่วนข้อสมมติ i.i.d. เป็นเงื่อนไขที่เพียงพอแต่ไม่จำเป็น CLT ยังมีรูปแบบอื่นสำหรับตัวแปรที่มีการแจกแจงต่างกัน หรือมีความสัมพันธ์กันในระดับที่ไม่สูงเกินไป โดยใช้เงื่อนไขอื่นแทน
#
# สำหรับ Uniform(0,1) และ $N$ เท่ากับ 30 ค่าทางทฤษฎีคือ
#
# $$E(\bar X) = 0.5, \qquad \text{s.d.}(\bar X) = \frac{1}{\sqrt{12\times 30}} \approx 0.0527$$
#
# | Stata | Python |
# |---|---|
# | `program onesample, rclass` | ฟังก์ชัน `one_sample(rng)` |
# | `return scalar meanforonesample = r(mean)` | `one_sample(rng).mean()` |
# | `simulate xbar = r(meanforonesample), seed(10101) reps(10000) nodots: onesample` | `rng.uniform(size=(10000, 30)).mean(axis=1)` |
# | `histogram xbar, normal xtitle("xbar from many samples")` | `ax.hist(...)` และ `stats.norm.pdf` |
#
# ในภาษา Python การจำลองทำได้โดยสร้างเมทริกซ์ที่แต่ละแถวเป็นตัวอย่าง 1 ชุด แล้วคำนวณค่าเฉลี่ยตามแถว วิธีนี้เร็วกว่าการวนรอบทีละชุด
#
# ### 4.2 ตัวอย่าง 1 ชุด
#
# เซลล์ต่อไปนี้สุ่มตัวอย่างขนาด 30 เพียง 1 ชุด และเปรียบเทียบค่าเฉลี่ยของตัวอย่างกับค่าทางทฤษฎี

# %%
SAMPLE_SIZE = 30


def one_sample(rng, n=SAMPLE_SIZE):
    """สุ่มตัวอย่าง 1 ชุดขนาด n จาก Uniform(0,1)"""
    return rng.uniform(size=n)


sample = one_sample(np.random.default_rng(SEED))
print(compare_with_theory({"x": sample}, {"x": (0.5, 1 / np.sqrt(12))}).round(4).to_string())

check = one_sample(np.random.default_rng(SEED)).mean()
print(f"\nmeanforonesample, same seed: {check:.7f}")

# %% [markdown]
# ค่าเฉลี่ยของตัวอย่างชุดนี้เท่ากับ 0.3994 ซึ่งต่ำกว่า 0.5 ประมาณ 1.9 เท่าของ s.d. ของค่าเฉลี่ยตัวอย่าง ตัวอย่างขนาด 30 เพียงชุดเดียวจึงอาจให้ค่าเฉลี่ยที่ห่างจากค่าจริงได้มาก การเรียกฟังก์ชันอีกครั้งด้วย seed เดิมให้ค่าเฉลี่ยเดียวกัน เนื่องจากฟังก์ชันใช้ลำดับเลขสุ่มชุดเดิม ส่วนผลของ Stata ในสไลด์บรรยาย (ไฟล์ PDF) หน้า 15 มีค่าเฉลี่ย 0.3803
#
# ### 4.3 ค่าเฉลี่ยจากตัวอย่าง 10,000 ชุด
#
# เซลล์ต่อไปนี้สุ่มตัวอย่างขนาด 30 จำนวน 10,000 ชุด และเปรียบเทียบการแจกแจงของค่าเฉลี่ยตัวอย่างกับการแจกแจงปกติตาม CLT

# %%
REPS_MEAN = 10_000                # จำนวนรอบเท่ากับการบรรยาย

rng = np.random.default_rng(SEED)
xbar = rng.uniform(size=(REPS_MEAN, SAMPLE_SIZE)).mean(axis=1)    # แต่ละแถวคือตัวอย่าง 1 ชุด

sd_xbar = 1 / np.sqrt(12 * SAMPLE_SIZE)
clt = pd.DataFrame(
    [
        ["Mean", xbar.mean(), 0.5, sd_xbar / np.sqrt(REPS_MEAN)],
        ["Std. dev.", xbar.std(ddof=1), sd_xbar, sd_xbar / np.sqrt(2 * REPS_MEAN)],
        ["Skewness", stats.skew(xbar), 0.0, np.sqrt(6 / REPS_MEAN)],
        ["Kurtosis", stats.kurtosis(xbar, fisher=False), 3 - 1.2 / SAMPLE_SIZE, np.sqrt(24 / REPS_MEAN)],
        ["Share |z| > 1.96", np.mean(np.abs((xbar - 0.5) / sd_xbar) > 1.96), 0.05, np.sqrt(0.05 * 0.95 / REPS_MEAN)],
    ],
    columns=["Statistic of xbar", "Simulated", "Theory", "MC s.e."],
).set_index("Statistic of xbar")
print(clt.round(4).to_string())
print(f"\nMin = {xbar.min():.4f}, Max = {xbar.max():.4f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(sample, bins=np.arange(0, 1.01, 0.1), density=True, color="0.65", edgecolor="white")
axes[0].set(title="One sample of 30 draws", xlabel="x from one sample", ylabel="Density")
axes[1].hist(xbar, bins=40, density=True, color="0.65", edgecolor="white")
grid = np.linspace(xbar.min(), xbar.max(), 300)
axes[1].plot(grid, stats.norm.pdf(grid, 0.5, sd_xbar), color="black", linewidth=2, label=f"N(0.5, {sd_xbar:.4f} squared)")
axes[1].set(title="10,000 sample means", xlabel="xbar from many samples", ylabel="Density")
axes[1].legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ค่าเฉลี่ยของ `xbar` เท่ากับ 0.4994 และส่วนเบี่ยงเบนมาตรฐานเท่ากับ 0.0525 ซึ่งใกล้เคียงกับค่าทางทฤษฎี 0.5 และ 0.0527 ผลของ Stata ในสไลด์บรรยาย (ไฟล์ PDF) หน้า 16 คือ 0.4998 และ 0.0521 ตามลำดับ ค่า skewness อยู่ใกล้ 0 และสัดส่วนของค่ามาตรฐานที่มีขนาดเกิน 1.96 เท่ากับ 0.0492 ใกล้เคียงกับ 0.05 ของการแจกแจงปกติ ส่วนค่า kurtosis เท่ากับ 2.9628 ใกล้เคียงกับค่าทางทฤษฎี 2.96 เมื่อ $N$ เท่ากับ 30 ค่านี้ต่ำกว่า 3 เล็กน้อย เนื่องจากการแจกแจงสม่ำเสมอมีค่า kurtosis ต่ำกว่าการแจกแจงปกติ และผลดังกล่าวลดลงเมื่อ $N$ เพิ่มขึ้น
#
# กราฟด้านซ้ายแสดงค่าสุ่ม 30 ค่าจากตัวอย่างชุดเดียว ซึ่งไม่มีรูปร่างของการแจกแจงปกติ ส่วนกราฟด้านขวาแสดงว่าค่าเฉลี่ยจากตัวอย่าง 10,000 ชุดมีการแจกแจงใกล้เคียงกับเส้นการแจกแจงปกติ CLT จึงกล่าวถึงการแจกแจงของค่าเฉลี่ยตัวอย่าง มิใช่การแจกแจงของข้อมูล
#
# ข้อผิดพลาดที่พบบ่อยคือ การสับสนระหว่างขนาดตัวอย่าง $N$ กับจำนวนรอบ $S$ การเพิ่ม $N$ ทำให้ `xbar` กระจุกตัวใกล้ 0.5 มากขึ้นและมีการแจกแจงใกล้ปกติมากขึ้น ขณะที่การเพิ่ม $S$ เพียงทำให้ภาพของการแจกแจงเดิมชัดขึ้น นอกจากนี้ ขนาดตัวอย่าง 30 ไม่ใช่เกณฑ์ที่ใช้ได้ทั่วไป การแจกแจงที่เบ้มากต้องใช้ตัวอย่างขนาดใหญ่กว่านี้

# %% [markdown]
# ## 5. คุณสมบัติของ OLS ในตัวอย่างจำกัด
#
# ### 5.1 แบบจำลองและข้อสมมติ
#
# การจำลองในหัวข้อนี้ประเมิน OLS เมื่อค่าคลาดเคลื่อนไม่ได้มีการแจกแจงปกติ โดยกำหนด DGP ดังนี้
#
# $$y_i = \beta_1 + \beta_2 x_i + u_i, \qquad x_i \sim \chi^2(1), \qquad u_i \sim \chi^2(1) - 1$$
#
# โดย $\beta_1 = 1$, $\beta_2 = 2$ และ $N = 150$ ค่าคลาดเคลื่อนมีค่าเฉลี่ย 0 ความแปรปรวน 2 skewness ประมาณ 2.83 และ kurtosis 15 จึงเบ้ขวามากเมื่อเทียบกับการแจกแจงปกติ ทั้งนี้ สัญลักษณ์ในบทนี้เป็นไปตามสไลด์บรรยาย (ไฟล์ PDF) โดย $\beta_1$ คือค่าคงที่ และ $\beta_2$ คือความชัน ส่วนสไลด์ HTML ของบทใช้ $\beta_0$ และ $\beta_1$ ตามลำดับ
#
# ข้อสมมติแต่ละข้อมีหน้าที่ต่างกัน ความเป็นอิสระของ $u$ กับ $x$ ประกอบกับการที่ $E(u)$ เท่ากับ 0 ทำให้ $E(u\mid x) = 0$ ซึ่งเพียงพอให้ OLS ไม่เอนเอียง (unbiased) นอกจากนี้ ความเป็นอิสระยังทำให้ $\text{Var}(u\mid x)$ เท่ากับ 2 สำหรับทุกค่าของ $x$ ค่าคลาดเคลื่อนจึงมีความแปรปรวนคงที่ (homoskedastic) และสูตร conventional standard error ของ OLS ซึ่งอาศัยความแปรปรวนคงที่ ใช้ได้ ส่วนการแจกแจงปกติของค่าคลาดเคลื่อนไม่จำเป็นต่อคุณสมบัติทั้ง 2 ข้อ แต่เป็นเงื่อนไขที่ทำให้ค่าสถิติ t มีการแจกแจง $t(N-2)$ พอดี เมื่อขาดเงื่อนไขนี้ การใช้ค่าวิกฤตจาก $t(148)$ จึงเป็นเพียงค่าประมาณที่อาศัย CLT
#
# การทดสอบใช้สมมติฐานหลัก $H_0: \beta_2 = 2$ ซึ่งเป็นจริงใน DGP
#
# $$t = \frac{\hat\beta_2 - 2}{\text{s.e.}(\hat\beta_2)}$$
#
# การทดสอบปฏิเสธสมมติฐานหลักเมื่อ $|t| > t_{0.975}(148)$ โดย $t_{0.975}(148)$ คือค่าวิกฤตของการทดสอบแบบ 2 ด้านที่ระดับนัยสำคัญ 0.05
#
# ขนาดของการทดสอบ (test size) คือความน่าจะเป็นที่จะปฏิเสธ $H_0$ เมื่อ $H_0$ เป็นจริง ซึ่งควรใกล้เคียงกับ 0.05
#
# | Stata | Python |
# |---|---|
# | `rchi2(1)-1` | `rng.chisquare(1, size=n) - 1` |
# | `regress y x` | `sm.OLS(y, sm.add_constant(x)).fit()` |
# | `_b[x]`, `_se[x]` | `fit.params["x"]`, `fit.bse["x"]` |
# | `invttail(148,.025)` | `stats.t.ppf(0.975, 148)` |
# | `2*ttail(148,abs(t))` | `2 * stats.t.sf(abs(t), 148)` |
# | `test x=2` | `fit.f_test("x = 2")` |
# | `simulate ..., reps(1000): chi2data` | `ols_by_row(Y, X)` กับเมทริกซ์ขนาด 1,000 × 150 |
# | `mean b2f se2f reject2f` | `mean_table(...)` |
#
# ### 5.2 การทดสอบจากข้อมูล 1 ชุด
#
# เซลล์ต่อไปนี้สร้างข้อมูล 1 ชุด และเปรียบเทียบการคำนวณค่าสถิติทดสอบด้วยมือกับคำสั่งสำเร็จรูป

# %%
NUM_OBS = 150                     # ขนาดตัวอย่าง N
NUM_SIMS = 1_000                  # จำนวนรอบ S
BETA1, BETA2 = 1, 2               # ค่าจริงของพารามิเตอร์
T_CRIT = stats.t.ppf(0.975, NUM_OBS - 2)

rng = np.random.default_rng(SEED)
one = pd.DataFrame({"x": rng.chisquare(1, size=NUM_OBS)})
u = rng.chisquare(1, size=NUM_OBS) - 1          # ค่าคลาดเคลื่อนที่ปรับให้มีค่าเฉลี่ย 0
one["y"] = BETA1 + BETA2 * one["x"] + u

fit = sm.OLS(one["y"], sm.add_constant(one[["x"]])).fit()
b2, se2 = fit.params["x"], fit.bse["x"]
t2 = (b2 - BETA2) / se2
p2 = 2 * stats.t.sf(abs(t2), NUM_OBS - 2)
print("Manual calculation")
print(f"  b2 = {b2:.6f}   se2 = {se2:.6f}   t2 = {t2:.6f}   p2 = {p2:.6f}   reject = {int(abs(t2) > T_CRIT)}")

test = fit.f_test("x = 2")
F = np.squeeze(test.fvalue).item()
print("Command: f_test('x = 2')")
print(f"  F(1, {NUM_OBS - 2}) = {F:.6f}   p = {np.squeeze(test.pvalue).item():.6f}   t2 squared = {t2**2:.6f}")

# %% [markdown]
# คำสั่ง `f_test` รายงานค่าสถิติ F เช่นเดียวกับ `test` ของ Stata เมื่อมีข้อจำกัดเพียง 1 ข้อ ค่า F เท่ากับกำลังสองของ t และ p-value เท่ากันทั้ง 2 วิธี ข้อมูลชุดนี้ให้ค่าประมาณ 1.9878 และ p-value 0.8070 จึงไม่ปฏิเสธสมมติฐานหลักที่ระดับนัยสำคัญ 0.05 ส่วนข้อมูลชุดแรกของ Stata ในสไลด์บรรยาย (ไฟล์ PDF) หน้า 23 ให้ค่าประมาณ 2.1590 และ p-value 0.0420 จึงปฏิเสธสมมติฐานหลัก แม้สมมติฐานหลักเป็นจริง ความต่างนี้แสดงให้เห็นว่าผลจากข้อมูลชุดเดียวไม่เพียงพอสำหรับการประเมินคุณสมบัติของการทดสอบ
#
# ### 5.3 การจำลอง 1,000 รอบ
#
# ฟังก์ชัน `ols_by_row` คำนวณ OLS ของข้อมูลทุกชุดพร้อมกันจากสูตร
#
# $$\hat\beta_2 = \frac{\sum_i (x_i-\bar x)(y_i-\bar y)}{\sum_i (x_i-\bar x)^2}, \qquad \text{s.e.}(\hat\beta_2) = \sqrt{\frac{\sum_i \hat u_i^2/(N-2)}{\sum_i (x_i-\bar x)^2}}$$

# %%
def ols_by_row(y, x):
    """ประมาณ y = a + b*x + e ด้วย OLS ทีละแถว (1 แถว = ข้อมูล 1 ชุด) คืนค่า b และ s.e. แบบ homoskedastic"""
    n = x.shape[1]
    xd = x - x.mean(axis=1, keepdims=True)
    yd = y - y.mean(axis=1, keepdims=True)
    sxx = (xd**2).sum(axis=1)
    b = (xd * yd).sum(axis=1) / sxx
    rss = ((yd - b[:, None] * xd) ** 2).sum(axis=1)
    return b, np.sqrt(rss / (n - 2) / sxx)


def mean_table(results):
    """ค่าเฉลี่ย Monte Carlo s.e. และช่วงความเชื่อมั่น 95% ตามแบบคำสั่ง mean ของ Stata"""
    s = len(results)
    out = pd.DataFrame({"Mean": results.mean(), "MC s.e.": results.std(ddof=1) / np.sqrt(s)})
    half = stats.t.ppf(0.975, s - 1) * out["MC s.e."]
    out["95% low"], out["95% high"] = out["Mean"] - half, out["Mean"] + half
    return out


rng = np.random.default_rng(SEED)
X = rng.chisquare(1, size=(NUM_SIMS, NUM_OBS))
U = rng.chisquare(1, size=(NUM_SIMS, NUM_OBS)) - 1
Y = BETA1 + BETA2 * X + U

b2f, se2f = ols_by_row(Y, X)
sim = pd.DataFrame({"b2f": b2f, "se2f": se2f})
sim["t2f"] = (sim["b2f"] - BETA2) / sim["se2f"]
sim["reject2f"] = (sim["t2f"].abs() > T_CRIT).astype(int)
sim["p2f"] = 2 * stats.t.sf(sim["t2f"].abs(), NUM_OBS - 2)

# ตรวจว่าการคำนวณทีละแถวให้ค่าเดียวกับ statsmodels
fit0 = sm.OLS(Y[0], sm.add_constant(X[0])).fit()
assert np.allclose([b2f[0], se2f[0]], [fit0.params[1], fit0.bse[1]])

names = ["b2f", "se2f", "reject2f"]
print("summarize b2f se2f reject2f")
print(sim[names].agg(["count", "mean", "std", "min", "max"]).T.round(4).to_string())
print("\nmean b2f se2f reject2f")
print(mean_table(sim[names]).round(4).to_string())

# %% [markdown]
# ตารางที่ 1 สรุปการกระจายของผลจากทุกรอบ ตารางที่ 2 แสดงค่าเฉลี่ยพร้อม MC s.e. และช่วงความเชื่อมั่นร้อยละ 95 ช่วงของ `b2f` อยู่ระหว่าง 1.9957 ถึง 2.0061 จึงครอบคลุมค่าจริง 2 ส่วนช่วงของ `reject2f` อยู่ระหว่าง 0.0408 ถึง 0.0692 จึงครอบคลุมระดับนัยสำคัญ 0.05 สำหรับการอ่านผล ค่า `std` ของ `b2f` ในตารางที่ 1 คือการกระจายของค่าประมาณระหว่างรอบ ส่วน `MC s.e.` ของ `b2f` ในตารางที่ 2 คือความแม่นยำของค่าเฉลี่ยจากการจำลอง ค่าทั้ง 2 นี้ต่างกัน $\sqrt{1000}$ เท่า หรือประมาณ 32 เท่า และไม่ควรใช้แทนกัน
#
# ### 5.4 การเทียบกับค่าทางทฤษฎี
#
# เนื่องจาก $x$ เป็นตัวแปรสุ่ม ความแปรปรวนของ $\hat\beta_2$ ในตัวอย่างขนาด 150 คือ
#
# $$\text{Var}(\hat\beta_2) = \sigma_u^2\, E\!\left[\frac{1}{\sum_i (x_i-\bar x)^2}\right]$$
#
# ค่าคาดหมายในสูตรนี้คำนวณจากการสุ่ม $x$ แยกต่างหาก 100,000 ชุด นอกจากนี้ ภายใต้ความแปรปรวนคงที่ ค่าคาดหมายของกำลังสองของ standard error เท่ากับ $\text{Var}(\hat\beta_2)$ พอดี ตารางจึงเทียบรากที่สองของค่าเฉลี่ยกำลังสอง (root mean square) ของ `se2f` กับค่าทางทฤษฎีเดียวกัน ส่วนค่าเฉลี่ยธรรมดาของ `se2f` ย่อมต่ำกว่าค่านี้เล็กน้อย

# %%
REPS_REFERENCE = 100_000          # จำนวนรอบสำหรับหาค่าคาดหมายของ 1/Sxx
ERROR_VAR = 2                     # Var(u) ของ DGP ในหัวข้อ 5.3

rng = np.random.default_rng(SEED + 1)
inv_sxx = np.concatenate([
    1 / (NUM_OBS * rng.chisquare(1, size=(10_000, NUM_OBS)).var(axis=1)) for _ in range(REPS_REFERENCE // 10_000)
])
sd_exact = np.sqrt(ERROR_VAR * inv_sxx.mean())
sd_asym = np.sqrt(ERROR_VAR / (NUM_OBS * 2))     # Var(x) = 2

kurt_b = stats.kurtosis(sim["b2f"], fisher=False)
sd_b = sim["b2f"].std(ddof=1)
rms_se = np.sqrt((sim["se2f"] ** 2).mean())
rows = [
    ["Mean of b2", sim["b2f"].mean(), 2.0, sd_exact / np.sqrt(NUM_SIMS)],
    ["Std. dev. of b2", sd_b, sd_exact, sd_b * np.sqrt((kurt_b - 1) / (4 * NUM_SIMS))],
    ["Root mean square of se2", rms_se, sd_exact, (sim["se2f"] ** 2).std(ddof=1) / np.sqrt(NUM_SIMS) / (2 * rms_se)],
    ["Rejection rate (nominal 5%)", sim["reject2f"].mean(), 0.05, np.sqrt(0.05 * 0.95 / NUM_SIMS)],
]
print(pd.DataFrame(rows, columns=["Quantity", "Simulated", "Theory", "MC s.e."]).set_index("Quantity").round(4).to_string())
print(f"\nLarge-sample approximation of the s.d. of b2: {sd_asym:.4f}")
print(f"Rejections in the left tail:  {(sim['t2f'] < -T_CRIT).mean():.3f}   (nominal 0.025)")
print(f"Rejections in the right tail: {(sim['t2f'] > T_CRIT).mean():.3f}   (nominal 0.025)")

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(sim["b2f"], bins=40, density=True, color="0.7", edgecolor="white")
axes[0].axvline(BETA2, color="black", linestyle="--", label="True value = 2")
axes[0].set(title="1,000 OLS estimates of beta2", xlabel="b2", ylabel="Density")
axes[0].legend()

grid = np.linspace(min(-4, sim["t2f"].min()), max(4, sim["t2f"].max()), 1000)
axes[1].plot(grid, stats.gaussian_kde(sim["t2f"])(grid), color="black", linewidth=2, label="Kernel density of t2")
axes[1].plot(grid, stats.t.pdf(grid, NUM_OBS - 2), color="tab:red", linestyle="--", label=f"t({NUM_OBS - 2}) density")
for c in (-T_CRIT, T_CRIT):
    axes[1].axvline(c, color="0.6", linewidth=1)
axes[1].set(title="t statistic for H0: beta2 = 2", xlabel="t2", ylabel="Density")
axes[1].legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 5.5 การแปลผล
#
# ค่าเฉลี่ยของค่าประมาณเท่ากับ 2.0009 ต่างจากค่าจริง 2 น้อยกว่า MC s.e. ซึ่งเท่ากับ 0.0027 ผลนี้สอดคล้องกับทฤษฎีที่ว่า OLS ไม่เอนเอียงภายใต้ $E(u\mid x) = 0$ แม้ค่าคลาดเคลื่อนเบ้มาก
#
# ส่วนเบี่ยงเบนมาตรฐานของค่าประมาณเท่ากับ 0.0838 ใกล้เคียงกับค่าเฉลี่ยของ standard error ที่เท่ากับ 0.0837 และค่าทางทฤษฎี 0.0856 นอกจากนี้ root mean square ของ `se2f` เท่ากับ 0.0857 ซึ่งใกล้เคียงกับค่าทางทฤษฎีเดียวกัน สูตร standard error จึงสะท้อนความผันผวนของค่าประมาณได้ดี ค่าประมาณสำหรับตัวอย่างขนาดใหญ่ $\sqrt{2/(150\times 2)}$ เท่ากับ 0.0816 ซึ่งต่ำกว่าค่าทางทฤษฎีของตัวอย่างขนาด 150 เล็กน้อย
#
# อัตราการปฏิเสธเท่ากับ 0.055 ต่างจาก 0.05 น้อยกว่า 1 เท่าของ MC s.e. ผลของ Stata ในสไลด์บรรยาย (ไฟล์ PDF) หน้า 23 คือ ค่าเฉลี่ยของค่าประมาณ 2.0005 ค่าเฉลี่ยของ standard error 0.0840 และอัตราการปฏิเสธ 0.046 ซึ่งให้ข้อสรุปเดียวกัน
#
# อย่างไรก็ตาม อัตราการปฏิเสธรวมไม่ได้แสดงความไม่สมมาตรของค่าสถิติ t การปฏิเสธในหางขวามีสัดส่วน 0.047 ขณะที่หางซ้ายมีเพียง 0.008 เทียบกับค่า 0.025 ต่อข้างหากค่าสถิติมีการแจกแจง $t(148)$ พอดี ดังนั้น การทดสอบแบบ 2 ด้านมีขนาดใกล้เคียง 0.05 แต่การทดสอบแบบด้านเดียวในกรณีนี้อาจมีขนาดคลาดเคลื่อนมาก ความไม่สมมาตรดังกล่าวเกิดจากการที่ทั้ง $x$ และ $u$ มีการแจกแจงเบ้ และจะลดลงเมื่อขนาดตัวอย่างเพิ่มขึ้น
#
# ผลนี้มีนัยต่อการเลือกรูปแบบของแบบจำลองด้วย เมื่อ $y$ มีการแจกแจงเบ้ ผู้วิจัยอาจกำหนดแบบจำลองของ $E(\ln y\mid x)$ แทน $E(y\mid x)$ หากเห็นว่าค่าคลาดเคลื่อนเข้าสู่สมการในรูปผลคูณ มิใช่ผลบวก ความเบ้ของค่าคลาดเคลื่อนเพียงอย่างเดียวจึงไม่เพียงพอสำหรับการเลือกแบบจำลองในรูป log ใน DGP ของหัวข้อนี้ ค่าคลาดเคลื่อนเข้าสู่สมการในรูปผลบวก แบบจำลองของ $E(y\mid x)$ จึงเหมาะสม แม้ค่าคลาดเคลื่อนเบ้มาก ในงานประยุกต์ ผู้วิจัยควรพิจารณารูปแบบของสมการและปริมาณทางเศรษฐศาสตร์ที่ต้องการประมาณร่วมกัน
#
# ### 5.6 การอ่านกราฟและข้อผิดพลาดที่พบบ่อย
#
# กราฟด้านซ้ายแสดงค่าประมาณ $\hat\beta_2$ จาก 1,000 รอบ ซึ่งกระจายรอบค่าจริง 2 โดยหางขวายาวกว่าหางซ้าย ส่วนกราฟด้านขวาเปรียบเทียบการแจกแจงของค่าสถิติ t กับ $t(148)$ โดยเส้นแนวตั้งคือค่าวิกฤต เส้นจำลองมียอดอยู่ทางซ้ายของ 0 หางขวาหนากว่าเส้นทฤษฎี และหางซ้ายบางกว่าเส้นทฤษฎี ลักษณะนี้สอดคล้องกับสัดส่วนการปฏิเสธ 0.047 ในหางขวา และ 0.008 ในหางซ้าย
#
# การอ่านกราฟลักษณะนี้พิจารณาจากพื้นที่ในหางทั้ง 2 ข้างที่เลยค่าวิกฤต หากพื้นที่รวมของการแจกแจงจำลองมากกว่าร้อยละ 5 การทดสอบปฏิเสธสมมติฐานหลักที่เป็นจริงบ่อยเกินไป (over-rejection) ซึ่งมักเกิดเมื่อการแจกแจงจำลองกว้างกว่าเส้นทฤษฎี ในทางกลับกัน หากพื้นที่รวมน้อยกว่าร้อยละ 5 การทดสอบปฏิเสธน้อยเกินไป (under-rejection) ทั้งนี้ การเทียบกับร้อยละ 5 ต้องคำนึงถึง MC s.e. ของอัตราการปฏิเสธด้วย
#
# ข้อผิดพลาดที่พบบ่อยคือ การสรุปว่า OLS ใช้ได้กับทุกกรณีจากการจำลองนี้ ผลข้างต้นใช้กับ DGP ที่กำหนดเท่านั้น หากค่าคลาดเคลื่อนมีความแปรปรวนที่ขึ้นกับ $x$ (heteroskedastic) OLS ยังไม่เอนเอียงภายใต้ $E(u\mid x)=0$ แต่ conventional standard error ไม่ถูกต้อง และควรใช้ robust standard error

# %% [markdown]
# ## 6. ความคลาดเคลื่อนในการวัดและความไม่คงเส้นคงวาของ OLS
#
# ### 6.1 แบบจำลองและข้อสมมติ
#
# ความคลาดเคลื่อนในการวัดตัวแปรอธิบายพบบ่อยในข้อมูลสำรวจ เช่น รายได้หรือจำนวนปีการศึกษาที่ผู้ตอบรายงานเอง แบบจำลอง classical errors-in-variables กำหนดให้
#
# $$y = \beta x^* + u, \qquad x = x^* + v$$
#
# โดย $x^* \sim N(0,9)$, $u \sim N(0,1)$, $v \sim N(0,1)$ และ $\beta = 1$ ผู้วิจัยสังเกตได้เฉพาะ $x$ มิใช่ $x^*$ ข้อสมมติสำคัญคือ $x^*$, $u$ และ $v$ เป็นอิสระต่อกัน ซึ่งทำให้คำนวณขนาดของความไม่คงเส้นคงวาได้
#
# ตัวประมาณค่ามีความคงเส้นคงวา (consistency) เมื่อค่าประมาณลู่เข้าสู่ค่าจริงในความน่าจะเป็น ขณะที่ขนาดตัวอย่างเพิ่มขึ้นอย่างไม่จำกัด ค่าที่ค่าประมาณลู่เข้าหาเรียกว่า probability limit (plim) หาก plim ไม่เท่ากับค่าจริง ตัวประมาณค่านั้นไม่คงเส้นคงวา คุณสมบัตินี้ต่างจากความไม่เอนเอียง ซึ่งกล่าวถึงค่าคาดหมายของค่าประมาณเมื่อขนาดตัวอย่างคงที่
#
# เมื่อแทน $x^* = x - v$ ค่าคลาดเคลื่อนของสมการที่ประมาณคือ $u - \beta v$ ซึ่งสัมพันธ์กับ $x$ ผ่าน $v$ ค่าประมาณ OLS จึงลู่เข้าสู่
#
# $$\text{plim}\,\hat\beta = \beta\,\frac{\sigma^2_{x^*}}{\sigma^2_{x^*}+\sigma^2_v} = \beta(1-s) = 0.9, \qquad s = \frac{\sigma_v^2}{\sigma_v^2+\sigma_{x^*}^2} = 0.1$$
#
# โดย $s$ คือสัดส่วนของความแปรปรวนของความคลาดเคลื่อนในการวัดต่อความแปรปรวนของ $x$ หาก $s$ เพิ่มขึ้น plim จะเข้าใกล้ 0 มากขึ้น การแสดงความไม่คงเส้นคงวาใช้ข้อมูลเพียง 1 ชุดที่มีขนาด 10,000 หน่วย เนื่องจากค่าประมาณในตัวอย่างใหญ่อยู่ใกล้ plim มาก
#
# | Stata | Python |
# |---|---|
# | `drawnorm xstar u v, means(mu) cov(sigmasq)` | `rng.multivariate_normal(mu, sigmasq, size=n)` |
# | `regress y x, noconstant` | `sm.OLS(y, x).fit()` โดยไม่เรียก `sm.add_constant` |
#
# ### 6.2 ผลการประมาณค่า
#
# เซลล์ต่อไปนี้สร้างข้อมูล 10,000 หน่วย และประมาณสมการ 2 สมการ สมการที่ 1 ใช้ $x^*$ ส่วนสมการที่ 2 ใช้ $x$

# %%
N_EIV = 10_000

rng = np.random.default_rng(SEED)
VAR_XSTAR, VAR_U, VAR_V = 9.0, 1.0, 1.0          # ความแปรปรวนของ xstar, u, v
mu = np.zeros(3)                                 # ค่าเฉลี่ยของ xstar, u, v
sigmasq = np.diag([VAR_XSTAR, VAR_U, VAR_V])     # เมทริกซ์ความแปรปรวนร่วม
plim_x = VAR_XSTAR / (VAR_XSTAR + VAR_V)         # plim ของสัมประสิทธิ์เมื่อใช้ x
xstar, u, v = rng.multivariate_normal(mu, sigmasq, size=N_EIV).T
eiv = pd.DataFrame({"xstar": xstar, "x": xstar + v, "y": 1 * xstar + u})

fit_true = sm.OLS(eiv["y"], eiv[["xstar"]]).fit()     # ไม่มีค่าคงที่
fit_obs = sm.OLS(eiv["y"], eiv[["x"]]).fit()

rows = {}
for label, f, plim, resid_var, xvar in [
    ("y on xstar", fit_true, 1.0, VAR_U, VAR_XSTAR),
    ("y on x", fit_obs, plim_x, VAR_U + plim_x * VAR_V, VAR_XSTAR + VAR_V),
]:
    name = f.params.index[0]
    low, high = f.conf_int().loc[name]
    rows[label] = {
        "Coef.": f.params[name], "Theory (plim)": plim, "Std. err.": f.bse[name],
        "Theory s.e.": np.sqrt(resid_var / (N_EIV * xvar)), "t": f.tvalues[name], "P>|t|": f.pvalues[name], "F": f.fvalue,
        "95% low": low, "95% high": high, "R-squared": f.rsquared, "Root MSE": np.sqrt(f.mse_resid),
    }
print(pd.DataFrame(rows).T.round(4).to_string())

# %% [markdown]
# แถวที่ 1 แสดงผลเมื่อใช้ตัวแปรที่วัดได้ถูกต้อง แถวที่ 2 แสดงผลเมื่อใช้ตัวแปรที่มีความคลาดเคลื่อน คอลัมน์ `t` และ `F` ทดสอบสมมติฐานหลักว่าสัมประสิทธิ์เท่ากับ 0 มิใช่เท่ากับค่าจริง 1 โดย `F` เท่ากับกำลังสองของ `t` คอลัมน์ `Theory s.e.` คือ standard error ตามทฤษฎีสำหรับตัวอย่างขนาดใหญ่ ส่วน R-squared ของสมการที่ไม่มีค่าคงที่คำนวณจากผลรวมกำลังสองที่ไม่ได้หักค่าเฉลี่ย ซึ่งเป็นวิธีเดียวกับ Stata คอลัมน์ `Root MSE` คือค่าประมาณของส่วนเบี่ยงเบนมาตรฐานของค่าคลาดเคลื่อน เมื่อใช้ $x$ แทน $x^*$ ค่านี้เพิ่มจาก 0.9835 เป็น 1.3684 และ R-squared ลดจาก 0.9041 เหลือ 0.8144 เนื่องจากความคลาดเคลื่อนในการวัดรวมอยู่ในค่าคลาดเคลื่อนของสมการ
#
# ### 6.3 การแปลผลและข้อจำกัด
#
# เมื่อใช้ $x^*$ ค่าประมาณเท่ากับ 1.0035 ใกล้เคียงกับค่าจริง 1 แต่เมื่อใช้ $x$ ค่าประมาณลดลงเหลือ 0.9008 ใกล้เคียงกับค่าทางทฤษฎี 0.9 ช่วงความเชื่อมั่นร้อยละ 95 อยู่ระหว่าง 0.8924 ถึง 0.9093 จึงไม่ครอบคลุมค่าจริง ผลของ Stata ในสไลด์บรรยาย (ไฟล์ PDF) หน้า 28 คือ 0.9002 และ standard error 0.0044 ซึ่งให้ข้อสรุปเดียวกัน
#
# ตัวอย่างนี้แสดงว่าค่าประมาณที่มี standard error ต่ำอาจห่างจากค่าจริงได้ ขนาดตัวอย่างที่เพิ่มขึ้นทำให้ค่าประมาณกระจุกตัวใกล้ 0.9 มากขึ้น แต่ไม่ทำให้เข้าใกล้ 1 ในทางเศรษฐศาสตร์ หากรายได้มีความคลาดเคลื่อนในการวัดแบบนี้ ผลของรายได้ที่ประมาณได้จะมีขนาดต่ำกว่าความเป็นจริง ปรากฏการณ์นี้เรียกว่า attenuation bias
#
# ข้อสรุปว่าค่าประมาณเอนเข้าหา 0 ใช้ได้กับกรณีที่มีตัวแปรอธิบายตัวเดียว และความคลาดเคลื่อนเป็นอิสระจากค่าจริงและจาก $u$ หากมีตัวแปรอธิบายหลายตัว หรือความคลาดเคลื่อนสัมพันธ์กับค่าจริง ทิศทางของความเอนเอียงอาจเปลี่ยนไป วิธีแก้ไขวิธีหนึ่งคือการใช้ตัวแปรเครื่องมือที่สัมพันธ์กับ $x^*$ แต่ไม่สัมพันธ์กับ $v$ และ $u$ ซึ่งอยู่ในบทที่ 4

# %% [markdown]
# ## 7. การจำลองเมื่อมีตัวแปรอธิบายภายใน
#
# ### 7.1 แบบจำลองและข้อสมมติ
#
# ตัวแปรอธิบายภายใน (endogenous regressor) คือตัวแปรอธิบายที่สัมพันธ์กับค่าคลาดเคลื่อน ซึ่งเป็นสาเหตุสำคัญของความไม่คงเส้นคงวาของ OLS สาเหตุที่พบบ่อยมี 3 ประการ ได้แก่ การละตัวแปรที่เกี่ยวข้อง (omitted variable) การกำหนดค่าพร้อมกันของตัวแปรตามและตัวแปรอธิบาย (simultaneity) และความคลาดเคลื่อนในการวัด (measurement error) DGP ของหัวข้อนี้คือ
#
# $$y = \beta_1 + \beta_2 x + u, \qquad x = z + 0.5u, \qquad u \sim N(0,1), \qquad z \sim N(0,1)$$
#
# โดย $\beta_1 = 10$, $\beta_2 = 2$, $N = 150$ และ $u$ เป็นอิสระจาก $z$ ตัวแปร $x$ จึงมีส่วนที่มาจาก $u$ โดยตรง ขณะที่ $z$ เป็นส่วนที่ไม่สัมพันธ์กับ $u$
#
# ความสัมพันธ์ระหว่าง $x$ กับ $u$ คำนวณจาก DGP ได้ดังนี้
#
# $$\text{Cov}(x,u) = 0.5, \qquad \text{Var}(x) = 1 + 0.5^2 = 1.25, \qquad \text{Corr}(x,u) = \frac{0.5}{\sqrt{1.25}} \approx 0.447$$
#
# ค่า 0.5 เป็นสัมประสิทธิ์ของ $u$ ในสมการของ $x$ และเท่ากับความแปรปรวนร่วม แต่ไม่ใช่สหสัมพันธ์ เนื่องจาก $x$ มีความแปรปรวนมากกว่า 1
#
# การถดถอย 3 แบบใช้ข้อมูลชุดเดียวกัน แบบที่ 1 คือ OLS ของ $y$ บน $x$ ซึ่งมีค่า plim ดังนี้
#
# $$\text{plim}\,\hat\beta = 2 + \frac{\text{Cov}(x,u)}{\text{Var}(x)} = 2 + \frac{0.5}{1.25} = 2.4$$
#
# แบบที่ 2 คือ OLS ของ $y$ บน $z$ เมื่อแทน $x$ ในสมการของ $y$ จะได้สมการและค่า plim ดังนี้
#
# $$y = 10 + 2z + (2\times 0.5 + 1)u = 10 + 2z + 2u, \quad \text{plim}\,\hat\pi = 2$$
#
# แบบที่ 3 คือ IV ที่ใช้ $z$ เป็นตัวแปรเครื่องมือของ $x$
#
# $$\hat\beta_{IV} = \frac{\sum_i (z_i-\bar z)(y_i-\bar y)}{\sum_i (z_i-\bar z)(x_i-\bar x)}, \quad \text{plim}\,\hat\beta_{IV} = 2$$
#
# การถดถอยแบบที่ 1 มีตัวแปรอธิบายภายใน แบบที่ 2 เป็นการถดถอยที่ do-file ใช้ และเป็นสมการลดรูป (reduced form) ซึ่ง $z$ ไม่สัมพันธ์กับค่าคลาดเคลื่อน $2u$ สัมประสิทธิ์ของ $z$ เท่ากับ $\beta_2$ คูณด้วยสัมประสิทธิ์ของ $z$ ในสมการของ $x$ ใน DGP นี้ สัมประสิทธิ์ตัวหลังเท่ากับ 1 สมการลดรูปจึงให้ค่าเท่ากับ $\beta_2$ หากสัมประสิทธิ์ดังกล่าวมีค่าอื่น สมการลดรูปจะไม่ให้ค่า $\beta_2$ ส่วน IV ต้องอาศัยข้อสมมติ 2 ข้อ คือ $z$ สัมพันธ์กับ $x$ (relevance) และ $z$ ไม่สัมพันธ์กับ $u$ (exogeneity)
#
# | Stata | Python |
# |---|---|
# | `regress y x` | `ols_by_row(Y, X)` |
# | `regress y z` | `ols_by_row(Y, Z)` |
# | `ivregress 2sls y (x = z), small` | `iv_by_row(Y, X, Z)` |
# | `mean b2r se2r reject2r` | `mean_table(...)` |
#
# ตัวเลือก `small` ของ `ivregress` ทำให้ standard error ใช้ตัวหาร $N-2$ และการทดสอบใช้การแจกแจง t เช่นเดียวกับ `iv_by_row` ตัวเลือกนี้ไม่มีผลต่อค่าสัมประสิทธิ์
#
# ### 7.2 ค่าทางทฤษฎีจาก DGP
#
# เซลล์ต่อไปนี้คำนวณความแปรปรวนร่วม สหสัมพันธ์ และ plim จากพารามิเตอร์ของ DGP ตามสูตรข้างต้น โดยไม่ใช้เลขสุ่ม

# %%
var_u, var_z = 1.0, 1.0
pi_z, gamma = 1.0, 0.5                           # x = pi_z*z + gamma*u
cov_xu = gamma * var_u
var_x = pi_z**2 * var_z + gamma**2 * var_u
corr_xu = cov_xu / np.sqrt(var_x * var_u)
plim_ols = 2 + cov_xu / var_x
target_rf = 2 * pi_z                             # ค่าจริงของสัมประสิทธิ์ในสมการลดรูป (beta_2 * pi_z)

print(f"Cov(x,u)  = {cov_xu:.3f}")
print(f"Var(x)    = {var_x:.3f}")
print(f"Corr(x,u) = {corr_xu:.3f}")
print(f"plim of OLS slope, y on x = 2 + {cov_xu:.2f}/{var_x:.2f} = {plim_ols:.3f}")

# %% [markdown]
# ### 7.3 การจำลอง 1,000 รอบ
#
# การจำลองใช้ข้อมูลชุดเดียวกันกับการถดถอยทั้ง 3 แบบ และทดสอบสมมติฐานหลักว่าสัมประสิทธิ์เท่ากับค่าจริงของแบบนั้น ค่าจริงของการถดถอย $y$ บน $x$ และ IV คือ $\beta_2 = 2$ ส่วนค่าจริงของสมการลดรูปคือ $\beta_2$ คูณด้วย `pi_z` ซึ่งเท่ากับ 2 เมื่อ `pi_z` เท่ากับ 1

# %%
rng = np.random.default_rng(SEED)
U = rng.normal(size=(NUM_SIMS, NUM_OBS))
Z = rng.normal(size=(NUM_SIMS, NUM_OBS))
X = gamma * U + pi_z * Z                         # ตัวแปรอธิบายภายใน
Y = 10 + 2 * X + U

b_x, se_x = ols_by_row(Y, X)                     # y บน x
b_z, se_z = ols_by_row(Y, Z)                     # y บน z ตาม do-file


def iv_by_row(y, x, z):
    """ประมาณค่า IV แบบตัวแปรเครื่องมือ 1 ตัว ทีละแถว"""
    n = x.shape[1]
    xd, yd, zd = (a - a.mean(axis=1, keepdims=True) for a in (x, y, z))
    szx = (zd * xd).sum(axis=1)
    b = (zd * yd).sum(axis=1) / szx
    rss = ((yd - b[:, None] * xd) ** 2).sum(axis=1)
    return b, np.sqrt(rss / (n - 2) * (zd**2).sum(axis=1)) / np.abs(szx)


b_iv, se_iv = iv_by_row(Y, X, Z)

# (ชื่อ, ค่าประมาณ, s.e., ค่าจริงของสัมประสิทธิ์, plim, ความแปรปรวนเชิงกำกับของ sqrt(N)*b)
designs = [
    ("OLS: y on x", b_x, se_x, 2.0, plim_ols, (var_u - cov_xu**2 / var_x) / var_x),
    ("OLS: y on z (do-file)", b_z, se_z, target_rf, target_rf, (2 * gamma + 1) ** 2 * var_u / var_z),
    ("IV: x, instrument z", b_iv, se_iv, 2.0, 2.0, var_u / (pi_z**2 * var_z)),
]
rows, spread = {}, {}
for label, b, se, target, plim, avar in designs:
    sd_th = np.sqrt(avar / NUM_OBS)
    shift = (plim - target) / sd_th
    rate_th = stats.nct.cdf(-T_CRIT, NUM_OBS - 2, shift) + stats.nct.sf(T_CRIT, NUM_OBS - 2, shift)
    reject = np.abs((b - target) / se) > T_CRIT
    rate = reject.mean()
    rows[label] = {
        "Mean b": b.mean(), "MC s.e.": b.std(ddof=1) / np.sqrt(NUM_SIMS), "Theory (plim)": plim, "Mean b - target": b.mean() - target,
        "S.d. of b": b.std(ddof=1), "Mean s.e.": se.mean(), "Theory s.d.": sd_th,
        "Rejection rate": rate, "Theory rate": rate_th, "MC s.e. of rate": np.sqrt(rate_th * (1 - rate_th) / NUM_SIMS),
    }
    q1, median, q3 = np.percentile(b, [25, 50, 75])
    spread[label] = {"Median b": median, "25th pct.": q1, "75th pct.": q3, "IQR": q3 - q1}
endo = pd.DataFrame(rows).T
endo.loc["IV: x, instrument z", "MC s.e."] = np.nan   # IV ไม่มีค่าคาดหมายที่จำกัด จึงไม่รายงาน MC s.e. ของค่าเฉลี่ย
print(endo.iloc[:, :4].round(4).to_string(na_rep="-"))
print()
print(endo.iloc[:, 4:].round(4).to_string())
print()
print(pd.DataFrame(spread).T.round(4).to_string())

print("\nmean b2r se2r reject2r   (y on z, as in the do-file)")
b2r = pd.DataFrame({"b2r": b_z, "se2r": se_z, "reject2r": (np.abs((b_z - target_rf) / se_z) > T_CRIT).astype(int)})
print(mean_table(b2r).round(4).to_string())

# %%
fig, ax = plt.subplots(figsize=(8, 4))
estimates = np.concatenate([b_x, b_z, b_iv])
grid = np.linspace(estimates.min() - 0.1, estimates.max() + 0.1, 500)
for label, b, style in [("OLS: y on x", b_x, "-"), ("OLS: y on z", b_z, ":"), ("IV: x, instrument z", b_iv, "--")]:
    ax.plot(grid, stats.gaussian_kde(b)(grid), linestyle=style, linewidth=2, label=label)
ax.axvline(2, color="black", linewidth=1, label="Structural coefficient = 2")
ax.axvline(target_rf, color="gray", linestyle="-.", linewidth=1, label=f"Reduced-form coefficient = {target_rf:g}")
ax.set(title="Sampling distributions of the slope", xlabel="Estimate", ylabel="Density")
ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# คอลัมน์ `Mean b` คือค่าเฉลี่ยของค่าประมาณ และ `Mean b - target` คือผลต่างจากค่าจริงของสัมประสิทธิ์ในการถดถอยแบบนั้น คอลัมน์ `S.d. of b` คือการกระจายของค่าประมาณระหว่างรอบ ซึ่งใช้เทียบกับ `Mean s.e.` และ `Theory s.d.` ค่า `Theory s.d.` มาจากทฤษฎีสำหรับตัวอย่างขนาดใหญ่ การถดถอย $y$ บน $x$ มีค่าเท่ากับ $\sqrt{0.64/150}$ เนื่องจากส่วนของ $u$ ที่ไม่สัมพันธ์กับ $x$ มีความแปรปรวน $1 - 0.5^2/1.25 = 0.8$ และเมื่อหารด้วย $\text{Var}(x)$ จะได้ 0.64 ส่วนการถดถอย $y$ บน $z$ และ IV มีค่าเท่ากับ $\sqrt{4/150}$ และ $\sqrt{1/150}$ ตามลำดับ
#
# คอลัมน์ `Rejection rate` คือสัดส่วนของรอบที่ปฏิเสธสมมติฐานหลักว่าสัมประสิทธิ์เท่ากับค่าจริง โดยสัมประสิทธิ์ในการถดถอย $y$ บน $x$ และ IV คือ $\beta_2$ ส่วนในการถดถอย $y$ บน $z$ คือ $\pi$ ของสมการลดรูป ซึ่งเท่ากับ $\beta_2$ คูณด้วย `pi_z` คอลัมน์ `Theory rate` คืออัตราการปฏิเสธโดยประมาณที่คำนวณจากการแจกแจง t แบบไม่มีศูนย์กลาง (noncentral t distribution) โดยใช้ผลต่างระหว่าง plim กับค่าจริงหารด้วย `Theory s.d.` เป็นพารามิเตอร์
#
# ตารางที่ 3 แสดงมัธยฐาน เปอร์เซ็นไทล์ที่ 25 และ 75 และพิสัยระหว่างควอร์ไทล์ (interquartile range: IQR) ของค่าประมาณ สำหรับ IV ตารางที่ 1 ไม่แสดง MC s.e. ของค่าเฉลี่ย เนื่องจากตัวประมาณค่านี้ไม่มีค่าคาดหมายที่มีค่าจำกัด ค่าเฉลี่ยและส่วนเบี่ยงเบนมาตรฐานของ IV จึงอธิบายได้เฉพาะค่าประมาณจากการจำลองชุดนี้ ส่วนมัธยฐานและ IQR เป็นสถิติสรุปที่เหมาะสมกว่า ตารางสุดท้ายแสดงผลของการถดถอย $y$ บน $z$ ในรูปแบบเดียวกับคำสั่ง `mean` ใน do-file
#
# ### 7.4 การแปลผล
#
# OLS ของ $y$ บน $x$ มีค่าเฉลี่ย 2.3987 สูงกว่าค่าจริงประมาณ 0.4 หรือร้อยละ 20 และใกล้เคียงกับ plim ที่ 2.4 การทดสอบปฏิเสธสมมติฐานหลักที่เป็นจริงในทุกรอบ ขนาดของการทดสอบจึงเท่ากับ 1 โดยประมาณ แทนที่จะเป็น 0.05 ค่าเฉลี่ยของ standard error เท่ากับ 0.0658 ใกล้เคียงกับส่วนเบี่ยงเบนมาตรฐานของค่าประมาณจากการจำลองที่ 0.0672 ดังนั้น การปฏิเสธที่มากเกินไปไม่ได้เกิดจาก standard error ที่ต่ำเกินไป แต่เกิดจากการที่การแจกแจงของค่าประมาณมีศูนย์กลางใกล้ 2.4 มิใช่ 2
#
# การถดถอย $y$ บน $z$ มีค่าเฉลี่ย 1.9980 และอัตราการปฏิเสธ 0.051 ซึ่งสอดคล้องกับค่าทางทฤษฎี ผลของ Stata ในสไลด์บรรยาย (ไฟล์ PDF) หน้า 31 มาจากการถดถอยแบบนี้ โดยมีค่าเฉลี่ย 1.9977 ค่าเฉลี่ยของ standard error 0.1644 และอัตราการปฏิเสธ 0.035 ผลในหน้าดังกล่าวจึงแสดงคุณสมบัติของสมการลดรูป ส่วนความเอนเอียงร้อยละ 20 ที่กล่าวถึงในสไลด์บรรยาย (ไฟล์ PDF) หน้า 30 เป็นผลของการถดถอย $y$ บน $x$
#
# IV มีค่าเฉลี่ย 1.9956 และอัตราการปฏิเสธ 0.043 ใกล้เคียงกับค่าจริงและระดับนัยสำคัญที่กำหนด อย่างไรก็ตาม ส่วนเบี่ยงเบนมาตรฐานของ IV เท่ากับ 0.0829 สูงกว่า OLS ที่เท่ากับ 0.0672 และ IQR ของ IV เท่ากับ 0.1106 สูงกว่า OLS ที่เท่ากับ 0.0909 ความคงเส้นคงวาของ IV จึงได้มาพร้อมกับความแม่นยำที่ลดลง
#
# กราฟแสดงความแตกต่างนี้ในรูปการแจกแจง เส้นของการถดถอย $y$ บน $x$ แคบที่สุด แต่มีศูนย์กลางใกล้ 2.4 และแทบไม่มีพื้นที่บริเวณค่าจริงซึ่งเท่ากับ 2 ส่วนเส้นของ IV มีศูนย์กลางใกล้ 2 และกว้างกว่าเส้นแรกเล็กน้อย สำหรับเส้นของการถดถอย $y$ บน $z$ มีศูนย์กลางใกล้ 2 เช่นกัน แต่กว้างที่สุด เนื่องจากค่าคลาดเคลื่อนของสมการนี้คือ $2u$ ซึ่งมีความแปรปรวนเท่ากับ 4
#
# ### 7.5 ผลของขนาดตัวอย่าง
#
# ตารางต่อไปนี้ใช้ข้อมูล 1 ชุดต่อขนาดตัวอย่าง เพื่อแสดงความต่างระหว่างตัวประมาณค่าที่คงเส้นคงวากับตัวประมาณค่าที่ไม่คงเส้นคงวา

# %%
rng = np.random.default_rng(SEED)
rows = []
for n in (150, 1_500, 15_000, 150_000, 1_500_000):
    u, z = rng.normal(size=(2, 1, n))
    x = gamma * u + pi_z * z
    y = 10 + 2 * x + u
    (bo, so), (bi, si) = ols_by_row(y, x), iv_by_row(y, x, z)
    rows.append({"N": n, "OLS b": bo[0], "OLS s.e.": so[0], "IV b": bi[0], "IV s.e.": si[0]})
print(pd.DataFrame(rows).set_index("N").round(4).to_string())

# %% [markdown]
# เมื่อขนาดตัวอย่างเพิ่มจาก 150 เป็น 1,500,000 standard error ของตัวประมาณค่าทั้ง 2 วิธีลดเหลือประมาณ 1 ใน 100 ของค่าเดิม ซึ่งสอดคล้องกับทฤษฎีที่ standard error แปรผันตาม $1/\sqrt{N}$ ที่ขนาดตัวอย่าง 1,500,000 ค่าประมาณ OLS เท่ากับ 2.4002 ส่วนค่าประมาณ IV เท่ากับ 1.9999 การเพิ่มขนาดตัวอย่างจึงไม่แก้ปัญหาที่เกิดจากตัวแปรอธิบายภายใน แต่ทำให้ OLS ให้ค่าที่ผิดด้วยความแม่นยำสูงขึ้น
#
# ### 7.6 ข้อจำกัดและข้อผิดพลาดที่พบบ่อย
#
# ทิศทางของความเอนเอียงขึ้นกับเครื่องหมายของ $\text{Cov}(x,u)$ ใน DGP นี้ความแปรปรวนร่วมเป็นบวก OLS จึงสูงกว่าค่าจริง หากความแปรปรวนร่วมเป็นลบ OLS จะต่ำกว่าค่าจริง ตัวอย่างในทางเศรษฐศาสตร์คือผลตอบแทนของการศึกษา หากความสามารถที่สังเกตไม่ได้เพิ่มทั้งจำนวนปีการศึกษาและค่าจ้าง OLS มีแนวโน้มประมาณผลของการศึกษาสูงเกินไป
#
# ในข้อมูลจริง ผู้วิจัยไม่ทราบค่าจริงและไม่เห็น $u$ จึงไม่สามารถเทียบค่าประมาณกับค่าจริงเหมือนในการจำลองได้ การใช้ IV ต้องอาศัยเหตุผลทางเศรษฐศาสตร์สนับสนุน exogeneity ของตัวแปรเครื่องมือ นอกจากนี้ IV ไม่ได้มีคุณสมบัติไม่เอนเอียงในตัวอย่างจำกัด แต่มีคุณสมบัติคงเส้นคงวา เมื่อมีตัวแปรเครื่องมือ 1 ตัวสำหรับตัวแปรอธิบายภายใน 1 ตัว ดังเช่นในหัวข้อนี้ ตัวประมาณค่า IV ไม่มีค่าเฉลี่ยและความแปรปรวนที่มีค่าจำกัดในทางทฤษฎี ค่าเฉลี่ยและส่วนเบี่ยงเบนมาตรฐานในหัวข้อ 7.3 จึงอธิบายได้เฉพาะค่าประมาณจากการจำลองชุดนี้ การสรุปผลการจำลองของ IV ควรใช้มัธยฐานและ IQR ซึ่งเท่ากับ 2.0024 และ 0.1106 ตามลำดับ โดยมัธยฐานใกล้เคียงกับค่าจริง
#
# ผลที่ดีในตัวอย่างนี้อาศัยความสัมพันธ์ที่สูงระหว่าง $z$ กับ $x$ หากความสัมพันธ์ดังกล่าวต่ำ (weak instrument) การแจกแจงของ IV อาจต่างจากการแจกแจงปกติมาก ประเด็นนี้อยู่ในบทที่ 4

# %% [markdown]
# ## สรุปท้ายบท
#
# การจำลองแบบมอนติคาร์โลช่วยให้ผู้วิจัยประเมินตัวประมาณค่าและการทดสอบภายใต้ DGP ที่ทราบค่าจริง ขั้นตอนเริ่มจากการสร้างค่าสุ่มที่มีการแจกแจงตามต้องการ และการเปรียบเทียบค่าเฉลี่ยและส่วนเบี่ยงเบนมาตรฐานของค่าสุ่มกับค่าทางทฤษฎี โดยใช้ Monte Carlo standard error เป็นเกณฑ์พิจารณาขนาดของผลต่าง
#
# ผลการจำลองแสดงว่าค่าเฉลี่ยของตัวอย่างขนาด 30 จาก Uniform(0,1) มีการแจกแจงใกล้ปกติ และ OLS ที่มีค่าคลาดเคลื่อนเบ้แต่เป็นอิสระจากตัวแปรอธิบายมีค่าเฉลี่ยใกล้ค่าจริง มี standard error ที่สะท้อนความผันผวนได้ดี และมีอัตราการปฏิเสธแบบ 2 ด้านใกล้ 0.05 แม้หางทั้ง 2 ข้างของค่าสถิติ t ไม่สมมาตร
#
# ในทางกลับกัน เมื่อตัวแปรอธิบายสัมพันธ์กับค่าคลาดเคลื่อน OLS ไม่คงเส้นคงวา ความคลาดเคลื่อนในการวัดทำให้ค่าประมาณลดจาก 1 เหลือประมาณ 0.9 และตัวแปรอธิบายภายในทำให้ค่าประมาณเพิ่มจาก 2 เป็นประมาณ 2.4 โดยการทดสอบปฏิเสธสมมติฐานหลักที่เป็นจริงในทุกรอบ การเพิ่มขนาดตัวอย่างไม่แก้ปัญหาทั้ง 2 กรณี ส่วน IV ให้ค่าประมาณใกล้ค่าจริง 2 เมื่อตัวแปรเครื่องมือมีทั้ง relevance และ exogeneity แต่มีความแม่นยำต่ำกว่า OLS ผู้วิจัยจึงควรพิจารณาก่อนว่า ข้อสมมติที่ว่าตัวแปรอธิบายไม่สัมพันธ์กับค่าคลาดเคลื่อนเหมาะสมหรือไม่ เนื่องจากขนาดตัวอย่างที่ใหญ่ไม่สามารถทดแทนข้อสมมตินี้ได้

# %% [markdown]
# ## แบบฝึกหัดท้ายบท
#
# 1. เปลี่ยน `NUM_SIMS` ในหัวข้อ 5 เป็น 10,000 รอบ แล้วเปรียบเทียบ MC s.e. ของค่าเฉลี่ยและของอัตราการปฏิเสธกับผลเดิม อธิบายว่าค่าใดเปลี่ยนตามจำนวนรอบ และค่าใดไม่เปลี่ยน
# 2. คำนวณกำลังของการทดสอบ (test power) ซึ่งคือความน่าจะเป็นที่จะปฏิเสธสมมติฐานหลักที่ไม่เป็นจริง โดยทดสอบ $H_0: \beta_2 = 2.5$ และ $H_0: \beta_2 = 2.1$ จากข้อมูลจำลองในหัวข้อ 5 จากนั้นเปลี่ยน `NUM_OBS` เป็น 50 และ 500 แล้วอธิบายปัจจัยที่กำหนดกำลังของการทดสอบ
# 3. เปลี่ยนการแจกแจงของค่าคลาดเคลื่อนในหัวข้อ 5 เป็นการแจกแจงปกติที่มีความแปรปรวนเท่ากับ 2 และ $t(5)$ ซึ่งมีความแปรปรวนเท่ากับ 5/3 โดยปรับค่า `ERROR_VAR` ในหัวข้อ 5.4 ให้ตรงกับการแจกแจงที่ใช้ จากนั้นเปรียบเทียบอัตราการปฏิเสธรวมและอัตราการปฏิเสธในหางแต่ละข้างกับผลเดิม
# 4. เปลี่ยนความแปรปรวนของ $v$ (`VAR_V`) ในหัวข้อ 6 เป็น 3 และ 9 คำนวณ plim จากสูตรก่อน แล้วเทียบกับค่าประมาณที่ได้จากข้อมูลจำลอง
# 5. เปลี่ยน DGP ในหัวข้อ 7 เป็น $x = 0.5z + 0.5u$ โดยกำหนด `pi_z` ในหัวข้อ 7.2 เท่ากับ 0.5 คำนวณ plim ของการถดถอยทั้ง 3 แบบ และอธิบายเหตุผลที่การถดถอย $y$ บน $z$ ประมาณค่า $\beta_2$ คูณด้วย `pi_z` ซึ่งไม่เท่ากับ $\beta_2$ อีกต่อไป

# %% [markdown]
# ## เอกสารอ้างอิง
#
# Cameron, A. C., & Trivedi, P. K. (2009). *Microeconometrics using Stata*. Stata Press.
