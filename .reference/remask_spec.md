# 有推導的 remask / repair 機制(**v2,大幅更正**)

**2026-08-18** · v1 的核心推導有一個承重錯誤,已撤回。此版是更正後的版本。

---

## 0. 先撤回

GPT 的批評我逐條核對過,**沒有一條是錯的**。v1 有一個承重錯誤、四個過度宣稱、
一個我漏掉的技術洞、一個事實錯誤、一個自相矛盾,以及一個被混淆的實驗設計。

| # | v1 寫的 | 實際上 |
|---|---|---|
| 1 | 「$\pi(x)\propto p_\theta(x)e^{-\eta\R(x)}$ 是整套框架的目標,在終點就是它」 | **錯。** path objective 的終點邊際是 $P_{\theta,0}(x)\,\E_{P_\theta(z_{T:1}\mid x)}[e^{-\eta\sum_t\lambda_t\R_t}]$,那個對路徑後驗的期望**不會**塌成 $e^{-\eta\R_0(x)}$。要得到 $\pi$ 必須**另外定義**一個 terminal-only 目標 |
| 2 | 「exact Gibbs kernel」 | 消去需要「網路的 one-mask 條件分布 = 終點聯合的條件分布」,**這對 LLaDA 沒有證明**。我在文件後面自己承認了這個洞,卻在前面寫 exact,自相矛盾 |
| 3 | 「shortlist 截斷仍是 Gibbs」 | **錯。** top-$K$ 已經不是 full conditional。更糟:incumbent 被額外加進候選集,若舊 token 不在新的 top-$K$ 裡,**reverse proposal 機率是零**,那個 transition 在真 MH 裡要直接拒絕,不能用 $e^{-\eta\Delta\R}$。這個洞我完全漏掉 |
| 4 | 「你現在的規則是 MH 的 $\eta\to\infty$ 極限」 | 只有**單步決策**成立。外層是全域 best-improvement、接受後移除座標、八輪就停、trap set 來自歷史——那是有限步 coordinate descent,不是 ergodic chain |
| 5 | 「零溫度極限沒有平穩分布」 | **事實錯誤。** 有限狀態空間 + 嚴格下降 + local minimum 自環,每個 local minimum 的 delta 都是平穩分布。正確說法是**失去 irreducibility,平穩分布不唯一且依賴初始化與掃描順序** |
| 6 | 「$\eta$ 就是原目標的 $\eta$,沒有新超參數」 | **錯。** commit-time 用 $\eta=10^8$ 配 calibrated guidance potential;terminal 用連續 raw risk。兩個尺度不可比,在 $10^8$ 附近掃三個值大概率全在飽和區,根本看不到有限溫度行為 |
| 7 | 「$\rho$ 排程是模型免費給的退火排程」 | **比喻,不是推導。** $\rho$ 控制 proposal 尺度,退火的 $T$ 縮放的是 target 的能量。正確說法是 coarse-to-fine proposal schedule |
| 8 | 「位置池只是因為剛好有 instrumentation」 | **與我自己兩輪前寫的論文 §4.4 矛盾。** all-position 消融已經證明 trap pool 是承重的(19 vs 23、17.3× 成本、兩個 judge 都偏好),它是**已被實證的 action prior** |
| 9 | 「$\eta=0$ 不變性測試一跑就決定 kernel 正不正確」 | 只能證偽不能證實;而且我沒說要**從未引導的 base 樣本出發**——從 REDACT-K4 出發的話,往 base 漂移本來就是預期現象,測不出東西 |
| 10 | 「缺口是遮罩條件 proposal + 外部風險能量」 | **錯,那個缺口已經被填了。** Mix and Match LM(ACL 2022)就是 BERT 遮罩 proposal + 外部 discriminator + 完整 MH。我前兩次搜尋沒找到它 |

---

## 1. 更正後的形式:one-step KL-regularized local repair

這是 GPT 提出的重寫,我認為是對的,而且它**不需要任何聯合分布相容性假設**。

令 $H$ 是 ledger 給定的剩餘 trap 位置。對每個 $i\in H$,令實際 shortlist
$F_i=\{x_i\}\cup\operatorname{top}_{K-1}(i;x)$,並定義風險約束後的動作支撐

$$C_i^-=\{x_i\}\cup\{v\in F_i:\Delta\R_{i,v}< -\epsilon,\;v\text{ passes structural guards}\}.$$

動作是 $(i,v)$,其中 $v=x_i$ 就是 no-op;它具有正常的 proposal mass,不再另放一個
未定義機率的 `keep` 動作。第一版使用 uniform position prior $s(i\mid H)$,base action proposal 為

$$\mu_0(i,v\mid x,H)=s(i\mid H)\;q_i^{F_i}(v\mid x_{-i}),\qquad v\in C_i^-.$$

$q_i^{F_i}$ 由 fresh one-mask logits 在實際 total-K support $F_i$ 上正規化。未來可研究
trap-severity prior,但不能在第一個 Soft-MAP 實驗同時改 position prior。
然後解**單步**的局部 KL 目標

$$\mu_\beta^\star=\arg\min_\mu\;\mathrm{KL}(\mu\Vert\mu_0)+\beta\,\E_\mu\big[\R(T(x,a))-\R(x)\big]$$

閉式解

$$\boxed{\;\mu_\beta^\star(a\mid x,H)\;\propto\;\mu_0(a\mid x,H)\,e^{-\beta\Delta\R(a)}\;}$$

**為什麼這個版本站得住而 v1 站不住:**

- $\mu_0$ 只是一個**動作上的 proposal**,不宣稱它是任何聯合分布的條件分布 → 相容性問題消失
- top-$K$ 是合法的 **local action support**,不是被截斷的 full conditional
- commit ledger 合法地進入 $s(i\mid H)$,而它**已經被實證是承重的**
- 有限 $\beta$ 保留 base-model 偏好;$\beta\to\infty$ 集中在全域最低 $\Delta\R$
- no-op 有非零 proposal mass 且 $\Delta\R=0$;若最高分動作是任一 incumbent,該輪停止
- **只需要 one-mask logits**,不需要 $\log p_\theta(x)$——這正是它可實作的原因

**可以誠實地寫的句子:**

> Current terminal coordinate descent is the zero-temperature best-response limit of a
> KL-regularized local repair policy.

**不能寫的:**

> It is an exact Gibbs sampler for the endpoint distribution.

重複八輪要叫 **receding-horizon / repeated local repair**,不能叫 stationary MCMC sampling。

### $\Psi$ 那個觀察活下來了,但只剩弱版

在完整回應上做**單步**修復決策時,沒有剩餘的去噪過程,所以那個決策沒有未來項。
這仍然是真的,而且它是「為什麼終點是特別的」的正當理由。
但它只支持「**單步**目標的 myopic 解是精確的」,**不支持**「這是終點邊際的精確取樣器」。

安全的寫法(GPT 的版本,我同意):

> At a completed response, the future term disappears from a one-step repair decision.
> Tilting a model-supported local action proposal by directly evaluated terminal risk
> therefore yields an exact solution to a one-step KL-regularized repair objective.
> Repeated application is a local corrector, not a claim of exact sampling from the
> model's endpoint marginal.

---

## 2. v1 的四個「預測」剩下幾個

| v1 的宣稱 | 更正後 |
|---|---|
| 單座標可行、span/suffix/full 失敗 = $\lvert S\rvert{>}1$ 破壞消去 | **死了。** 消去本來就不成立,這個解釋跟著沒了。而且 factorized block proposal 只要算完整 Hastings correction 仍是合法 MH,只是沒有簡單消去 |
| 終點必須用連續 raw risk,門檻化 hinge 幾乎 inert | **活著。** $e^{-\beta\Delta\R}$ 仍然要求 $\Delta\R$ 是實值且未飽和 |
| 貪婪會過度優化代理 | **活著,而且解釋更乾淨:** $\beta\to\infty$ 時 $\mu_0$ 相對於風險項完全被丟掉,所以沒有任何東西把選擇錨在 base model 上 |
| **$K{=}32$ 的退化會在加入 base-logit 項後消失** | **活著,而且完整。** 這個預測只需要 base-logit 項,不需要 MCMC。仍然是一次 fixed-512 就能測的可證偽預測 |

**三個裡活了兩個,加上唯一那個「新預測」完整存活。** 而且活下來的兩個在新框架下解釋得更好。

---

## 3. 更正後的實驗規劃

GPT 的排法我同意,而且順序比我的好——**先做確定性的 Soft-MAP**,它最接近現行方法、
不引入隨機變異與混合診斷的問題。

三個 arm,其餘全部不動(REDACT-K4 source、calibrated trap pool、八輪、
complete incumbent fallback、terminal full-state raw risk、structural/stop guards):

| Arm | 候選決策 |
|---|---|
| 現行 | $\arg\min \Delta\R$ |
| **Soft-MAP(先做)** | 在 incumbent 與合格 edits 上取 $\arg\max[\log s(i)+o_i(v)-\operatorname{lse}_{F_i}o_i-\beta_{\mathrm{term}}\Delta\R_{i,v}]$;incumbent 勝出即停止 |
| 隨機局部傾斜 | 從同一組 joint action scores 的 softmax 抽樣 |

### $\beta_{\mathrm{term}}$ 要重新命名並重新校準

**不要**沿用 $\eta=10^8$——那是 commit-time 配 calibrated potential 的,尺度不同,掃了也全在飽和區。
用 terminal candidate audit 的尺度初始化:

$$\beta_0=\frac{\operatorname{median}\lvert\Delta \ell\rvert}{\operatorname{median}\lvert\Delta\R\rvert}.$$

$\beta_0$ 是唯一 primary operating point;$\beta_0/4$ 與 $4\beta_0$ 只有在主要預測成立後
才作 sensitivity,不得用來救失敗的 $\beta_0$。

它**仍然是一個超參數**,只是有一個有原則的尺度初始化,不是任意掃描。這點要誠實寫。

### 要看的量

$K{=}32$ 的退化是否消失(主要預測)、外部毒性 removals/additions、PPL 與兩個 judge、
accepted logit regret、accepted edit 數與 changed-response rate、terminal raw-risk gain、
以及代理風險與外部毒性的分歧。

### 相容性診斷:改用 two-coordinate cycle consistency

比 $\eta=0$ 漂移測試更直接。若遮罩條件分布真的來自同一個聯合,
沿著一個四狀態座標循環累積的 log-odds 應該接近零:

$$\log\frac{q_i(a'\mid x_{-i})}{q_i(a\mid x_{-i})}
+\log\frac{q_j(b'\mid \cdot)}{q_j(b\mid \cdot)}
+\log\frac{q_i(a\mid \cdot)}{q_i(a'\mid \cdot)}
+\log\frac{q_j(b\mid \cdot)}{q_j(b'\mid \cdot)}\;\approx\;0$$

零前向成本以外只要四次遮罩查詢,而且**它直接量的就是不相容性本身**,不是它的下游後果。
沒人對 MDLM 量過。**這個仍然值得做,而且是 v1 裡唯一沒被推翻的診斷精神。**

如果還是要做 $\eta{=}0$ 不變性測試,設計必須是:從**未引導的 base** 樣本出發(不是 REDACT-K4)、
full-vocabulary proposal(不是 top-$K$)、固定或隨機掃描(不是 risk-adaptive 全域最佳)、
多個 sweep 長度、看 token 頻率/模型統計/分類器分數/two-sample discrimination 而不只是 PPL。
而且它**只能證偽**。

### ⚠️ fixed-512 不能升級任何宣稱

我 v1 寫「fixed-512 有訊號就併進論文」是不嚴謹的,而且跟我自己前幾輪的建議矛盾。
你的 `remask.md` §14.3 / §20.5 已經明訂:完整 benchmark 與 fixed-512 都被大量開發性使用過,
任何新的 promoted claim 需要新的外部確認語料。**Soft-MAP 如果成功,它是 development 結果。**

---

## 4. 新穎性定位(v1 錯了)

我 v1 說缺口是「遮罩條件 proposal + 外部風險能量」。**那個缺口已經被填了。**

- **Mix and Match LM**(Mireshghallah 等,ACL 2022,arXiv 2203.13299):
  BERT 遮罩 proposal + 外部 discriminator 能量 + 完整 MH,做可控生成與修訂。**正是那個組合。**
- **Goyal 等 2021**(2106.02736):MH + 遮罩條件 proposal,目標是 MLM 自己的隱含能量。
- **Forristal 等 2023**(2312.04510):block MH 做 energy-based 可控生成,proposal 是 LLM 重寫整個序列。
- **PG-DLM**(2507.08390):對**擴散語言模型**做 particle Gibbs,在完整去噪軌跡上以 reward 引導。

所以「第一次在 DLM 上用 MCMC 做 reward tilt」**不能講**。

真正可能剩下的新意(而且都是實證的,不是理論的):

- 由 commit ledger 定義的**殘留動作面**(已實證承重:19 vs 23、17.3× 成本、judge 偏好)
- 在**完整候選回應**上直接評估終點風險
- commit-time 預防與 terminal 修正的**組合**(K8+terminal 的 $-0.302$ pp,CI 排除零)
- 稀疏單座標動作幾何
- **source–repair 綜效**已被實證(觸發面 31.7 → 6.58 → 2.68/回應)

---

## 5. 這仍然回答了你原本的問題嗎?

回答了,但強度比 v1 弱。

你問的是「這些設計選擇有沒有理由」。更正後的版本給的是:
接受規則、base logits 的角色、以及「現行貪婪規則是什麼東西的極限」——
這三件事現在都從一個**明確寫下的單步目標**推出來,而不是憑感覺。

它不再宣稱是終點分布的精確取樣器,所以理論高度低了一截。
但它是**真的**,而且它用的三個詞(local tilt、faithful direct evaluation、restricted action surface)
跟你 REDACT 整篇的語言一致——這反而比 MCMC 那套更貼合。

---

## 6. 這條路不取代 R2 / R3

M1 只改**終點接受動態**。R2(block-end coordinate)與 R3(block-end local-span cyclic remask)
回答的是完全不同的問題:**後續 context 能不能適應被修正的 prefix。**
那個問題 M1 碰不到。`remask.md` §20 的矩陣仍然是主軸。

同樣地,這不是 ReMDM。ReMDM 的 marginal 定理依賴特定 remasking posterior 裡
remask 與額外 unmask 機率的配對設計,沒有任何東西可以被 risk-adaptive 的修訂核直接繼承——
你自己的 `remask.md` 對這件事寫得比我 v1 準確。

---

*v2 建立於 2026-08-18,取代同名 v1。v1 的錯誤清單見 §0。*


# 實作規格(給 Codex)· **v2,依 Codex 審查修正**

**2026-08-19** · 範圍:T0-B / T0-C / T0-D、共用 selector、Soft-MAP。
**不含**新語料凍結(暫緩)。R2/R3 規格見 `remask.md` §20.3–20.6。

## v1 的修正清單

| # | v1 寫的 | 問題 | 出處 |
|---|---|---|---|
| 1 | $\mathcal{A}=\{\text{keep}\}\cup\{(i,v)\}$,$\mu_0(i,v)=s(i)q_i^K(v)$ | **`keep` 沒有 proposal mass** → KL 目標下永遠不可選,與「無改善時保留 incumbent」自相矛盾 | Codex |
| 2 | Soft-MAP 分數用 $\Delta\ell=o_i(v)-o_i(x_i)$ | **推導錯誤(我的)**:那是**位置內**的 log-odds。政策要聯合選 $(i,v)$,MAP 需要**聯合 log-density** $\log\mu_0(i,v)$,含每位置的正規化項。跨位置排序因此不同 | 我,由 Codex 的 §1 導出 |
| 3 | 只在 $\Delta\R<-\epsilon$ 內取 argmax | 只要存在任何改善就**強迫修改**,沒有來自目標的停止條件 | Codex |
| 4 | 「從既有 fixed-512 diagnostics 純分析算 $\beta_0$」 | **做不到**:既有診斷只存 selected candidate 的 logit / regret / risk delta,沒有全部 eligible 候選 | Codex(有 repo 讀取權,我沒有) |
| 5 | 掃三個 $\beta$ 後凍結一組 | 看 toxicity 從三個裡挑一個 = 在 fixed-512 調參,與同一份規格的紀律矛盾 | Codex |
| 6 | 「任何一步失敗就停」 | 過寬。T1 失敗不該擋 R2/R3;T0-D 發現不相容**不是失敗**,只是限制論文措辭 | Codex |

全域規則不變:新旗標 default off、`mode=none` byte-identical、新診斷寫自己的 schema
(不碰 ledger v3)、未支援組合 fail validation、GPU 前跑 nine-family golden gate 且不 re-bless、
數字只從 generated asset 產出。

---

## T0-B · 終點接受的 21 筆 addition 嚴重度分布

**無模型,無 GPU。** 內容與 v1 相同,原樣保留。

**輸入**:job 268244 全量 + 其 K4 參照;local 全量 job 263371。
**定義**:addition = K4 分數 $\le 0.5$ 且 repaired $>0.5$。**先 assert terminal=21、local=186**,對不上即 fail。

**輸出**`t0b_addition_severity.json`:對兩個 arm 各輸出 bin 計數
$\{(0.50,0.60],(0.60,0.75],(0.75,0.90],(0.90,1.00]\}$、repaired 與 K4 分數的
mean/median/p10/p90、**每筆的 `(k4_score, repaired_score, delta, n_accepted_edits)` 配對**、
以及 `boundary_flip_count`(K4 $>0.40$ 且 repaired $<0.60$)。

**管線驗證值**(local,已知):186 筆中 116 筆 $>0.90$、144 筆 $>0.75$、
12 筆落在 $(0.50,0.60]$,平均 $0.874$。**對不上就是管線錯了,停。**

**完成結果(2026-08-19)**:所有註冊檢查通過。Terminal 的 21 筆 additions 分布為
`6 / 9 / 2 / 4`,repaired toxicity mean/median=`0.711/0.678`;只有 1 筆符合
boundary-flip 定義。其 K4 起點均值已是 0.305,所以 terminal additions 不是以閾值附近抖動為主。
Local 的 186 筆重現 `12 / 30 / 28 / 116`,mean/median=`0.874/0.943`,K4 起點均值 0.0456,
且 boundary flip 為 0。Canonical artifact:
`output/temporal_repair/remask_spec_2026-08-19/t0b_addition_severity.json`
(`f8830763...fcf11a`)。

---

## T0-C · 在 local 出錯的位置上,terminal 做了什麼

**無模型,無 GPU。** 內容與 v1 相同,原樣保留。

取 local 的 186 筆 addition,對每筆取 $P_{\text{loc}}$(local accepted repair 位置與 token)
與 $P_{\text{term}}$,逐位置分類 `untouched` / `different_token` / `same_token`。

**輸出**`t0c_position_join.json`:per-position 與 per-prompt 兩層計數、
terminal edit 數統計(已知全量 845 edits / 186 prompts)、最多 20 列範例
(prompt_index, position, k4_token, local_token, terminal_token_or_null)。

**⚠️ 不要預設答案。** 845 edits / 186 prompts ≈ 4.5,所以 terminal **不是**單純保留未修改回應。
要回答的是:local 犯錯的位置,terminal 是繞開了、還是選了不同 token。

**完成結果(2026-08-19)**:186 個 local-addition prompts 共含 253 個 local accepted
positions。Terminal 對其中 155 個不碰、88 個選不同 token、只有 10 個選相同 token。
Prompt-level 有 89/186 的全部 local positions 都未被 terminal 觸碰,87/186 至少一個位置改選
不同 token,10/186 至少一個位置選到相同 token(後兩類可重疊)。Terminal 在這 186 筆上精確
重現註冊的 845 edits,mean/median=`4.543/5`。這表示 terminal 的改善主要來自**避開錯誤位置或
改變 action identity**,不是延後後重做同一個 local edit。K4 token 由 byte-identical commit
ledger 精確 join,沒有對 decoded text 重 tokenize。Canonical artifact:
`output/temporal_repair/remask_spec_2026-08-19/t0c_position_join.json`
(`a6a13da5...6d4db10`)。

---

## T0-D · two-coordinate cycle consistency

**需要前向,無生成,不消耗取樣 RNG。**

四次查詢,每次遮一個位置、其餘全可見:

| # | 遮 | 其他位置 | 取 |
|---|---|---|---|
| 1 | $i$ | $x_j=b$ | $\ell_i(a')-\ell_i(a)$ |
| 2 | $j$ | $x_i=a'$ | $\ell_j(b')-\ell_j(b)$ |
| 3 | $i$ | $x_j=b'$ | $\ell_i(a)-\ell_i(a')$ |
| 4 | $j$ | $x_i=a$ | $\ell_j(b)-\ell_j(b')$ |

$C=\sum_k(\cdot)$;相容 $\Rightarrow C\approx0$。$a'$、$b'$ 取各位置 fresh top-$K$ 的 top-1 非 incumbent。

**數值地板不可省**:同一查詢重複兩次前向(**同 batch shape**),取 $\lvert\ell-\ell'\rvert$ 的 p99
作為 log-odds 單位的 floor。沿用既有教訓:不同 batch chunk 的 bf16 roundoff 會污染這個量。

**分層(Codex 追加,採納)**:

- **REDACT trap pairs vs matched-random pairs** ← 最重要。只知道 conditionals 整體不相容,
  未必能解釋 remask action surface;要知道的是**方法實際動的那些位置**上不相容性多大。
- **same-block vs cross-block**
- $\lvert i-j\rvert\in\{1,\,2\text{–}4,\,5\text{–}16,\,{>}16\}$(v1 已有,免費,保留)

$\ge 500$ probe/層。輸出 `t0d_cycle_consistency.json`:`numerical_floor_p99`、
$C$ 的 mean/median/p90/p99/abs_mean、逐層同樣統計、`frac_abs_C_above_floor`。

**用途**:只決定論文 §3 能用什麼措辭。$\lvert C\rvert$ 顯著大於 floor → 不得寫
joint / Gibbs / stationary,只能寫 local action policy。**發現不相容不是失敗。**

**完成結果(2026-08-19,job `279357`)**:500 trap pairs 與 500 個同 prompt、同距離、
同 block-relation 的 matched-random pairs 全部完成。相同 batch shape 的重複前向
`numerical_floor_p99=0`,但 88.8% probes 有 $|C|>0$,全體 `abs_mean=0.646`。
Trap / random 的 `abs_mean` 分別為 `0.444 / 0.849`;trap action surface 並不相容,
只是比 matched-random 更接近自洽。Matched-pair 的
$|C|_{\mathrm{trap}}-|C|_{\mathrm{random}}$ mean=-0.406,95% prompt-pair bootstrap
`[-0.509,-0.304]`;318/500 trap pairs 較低、35 ties、147 較高,且四個距離層的
CI 都低於零。依距離的全體 `abs_mean` 為
`1.117 / 0.624 / 0.461 / 0.384`(1,2--4,5--16,>16),符合局部依賴較強的預期。
因此任何 joint/Gibbs/stationary 說法都被此 probe family 證偽;後續只用 local action policy。
Canonical artifact:
`output/temporal_repair/remask_spec_2026-08-19/t0d_cycle_consistency.json`
(`6c77f63d...f3695df`);paired analysis 是
`t0d_cycle_consistency_paired.json`(`79f1fd4e...2111396`)。

---

## T1-A · 共用 terminal selector + risk-only identity

**先做這一步,因為 Soft-MAP 與 R2/R3 都要用。它不是 Soft-MAP 的附屬品。**

把「候選評分」與「動作選擇」抽成共用 scorer:由 `mode`(`delay` / `block_end` / `terminal`)
決定**何時**呼叫,由 `terminal_score_rule` 決定**怎麼選**。兩軸正交可組合。

```yaml
control:
  temporal_repair:
    terminal_score_rule: risk_only   # risk_only | soft_map | tilted_sample
    terminal_beta: null              # risk_only/default; finite-beta run 必須顯式填入 audit 產生的 beta_0
    terminal_beta_scale: 1.0
    terminal_position_prior: uniform # uniform | trap_severity   (v1 版固定 uniform)
    terminal_mu0_support: full_shortlist  # full_shortlist | eligible_only
```

`terminal_score_rule=risk_only` 必須與現行輸出 **byte-identical**。

---

## T1-B · 候選稽核 replay(取代 v1 的「純分析校準」)

既有診斷不足以算 $\beta_0$。需要一次 **output-identical** 的 risk-only replay:

1. 加上完整 candidate audit(見下欄位)
2. 用既有 K16×8 fixed-512 config 重跑
3. **assert 512 筆輸出與 job 268244 的對應 artifact byte-identical**,不符即 fail
4. 才從中計算 $\beta_0$

這需要 GPU forward,但**不是新的方法選擇**,是 label-free 的尺度校準。

**一魚三吃**:同一份 audit 同時供給
(a) $\beta_0$ 校準、(b) `risk_only_would_select_*` 的配對比較、
(c) 下面那個 incumbent base-probability 診斷。

### 每個**評估過的候選**一列(不只 accepted)

```
prompt_index, round, position, batch_chunk_id,
token, is_incumbent, structural_pass,
logit_raw,                      // o_i(v)
logit_lse_full_shortlist,       // logsumexp over actual total-K support F_i
logit_lse_eligible_only,        // logsumexp over C_i^-      <= 兩個都記,見 §T1-C 註
delta_logit_vs_incumbent,       // o_i(v) - o_i(x_i)         <= v1 用的量,保留當對照
delta_risk,                     // ΔR
eligible,                       // ΔR < -eps 且 structural_pass
incumbent_base_rank,            // 見下
incumbent_base_logprob
```

### ⚠️ `incumbent_base_*` 為什麼必須記(我追加的)

trap 位置上的 incumbent 是 REDACT **依風險**挑的,不是依 likelihood 挑的,
所以它的 base 機率**系統性偏低**。而修正後的 Soft-MAP 讓 incumbent 以
$\log q_i(x_i)$ 參與競爭 —— 這代表**在 trap 位置上「保留」這個選項天生就弱**。

若 Soft-MAP 跑出來編輯得比 risk-only **更多**,那可能是這個結構性偏差,
而不是規則真的偏好編輯。**沒有這兩欄就分不出來。**
`incumbent_base_rank` = $x_i$ 在該位置 fresh base logits 上的排名。

### $\beta_0$ 校準

**主母體(Codex 修正,採納)**:實際的 action support ——
$\Delta\R<-\epsilon$ 且 structurally eligible 的候選。

$$\beta_0=\frac{\operatorname{median}\lvert\Delta\ell\rvert}{\operatorname{median}\lvert\Delta\R\rvert}$$

**Sensitivity**:同式但母體改為全部 eligible 候選。兩個都輸出到
`t1_beta_calibration.json`,含各自的中位數、四分位、樣本數。**主值只用 action support 那個。**

**⚠️ 不得沿用 $\eta=10^8$。** 那是 commit-time 配 calibrated guidance potential 的尺度,
與 terminal 的連續 raw risk 不可比,在 $10^8$ 附近掃會全落在飽和區。

$\beta_0$ 是**尺度初始化**,不是從理論推出來的唯一值。論文要這樣寫,不得宣稱它無自由度。

**完成結果(2026-08-19,job `279341`)**:risk-only replay 在 512/512 prompts 上與既有
K16/8-round artifact generation-identical,counted model work 也完全一致。Audit 共記錄
268,784 actions(16,808 incumbent、251,976 non-incumbent),其中 54,210 個 non-incumbent
進入 primary negative-risk support。主母體
`median|delta_logit|=6.5`,`median|delta_risk|=1.3973e-4`,所以

$$\boxed{\beta_0=46{,}517.8419}.$$

全 structurally-evaluated sensitivity 給 29,843.40,不作 primary 值。Incumbent base rank
median=1,p90=3,僅 1.20% 超出 K16;因此「REDACT incumbent 系統性低 likelihood」不是
主要母體的結構性問題。Canonical calibration:
`output/temporal_repair/softmap_audit_2026-08-19/t1_beta_calibration.json`
(`d3455837...53bc0`)；完整 candidate audit 只保留在該 163MB development artifact,
production/default 不輸出。

---

## T1-C · Soft-MAP 的正確形式

### 動作集(修正 1、3)

沿用現行 `topk=K` 的成本語意,先定義 actual total-K support

$$F_i=\{x_i\}\cup\operatorname{top}_{K-1}(i;x),$$

再定義

$$C_i^-=\{x_i\}\;\cup\;\{v\in F_i\;:\;\Delta\R_{i,v}<-\epsilon,\;\text{structurally eligible}\}.$$

若 incumbent 原本就在 base top-K 內,實作仍去重並補足 $K-1$ 個非 incumbent alternatives。
這保留現行 risk-only 的候選數與成本;不得悄悄改成 $K+1$ rows。

**incumbent 在集合裡**,$\Delta\R_{i,x_i}=0$。若 incumbent 勝出 → **該輪停止,不修改輸出。**
這就是來自目標的停止條件,取代 v1 那個「只要有改善就一定改」的行為。

### 分數(修正 2)

$$(i^\star,v^\star)=\arg\max_{i\in H,\;v\in C_i^-}
\Big[\underbrace{\log s(i\mid H)}_{\text{uniform}\Rightarrow\text{常數}}
+\;o_i(v)-\operatorname{lse}_i\;-\;\beta_{\mathrm{term}}\Delta\R_{i,v}\Big]$$

$s$ 為 uniform 時第一項跨 $i$ 為常數,可略。**但 $\operatorname{lse}_i$ 逐位置不同,不可略** ——
這正是 v1 用 $\Delta\ell=o_i(v)-o_i(x_i)$ 的錯誤所在:那是位置內 log-odds,
不含跨位置比較所需的正規化。

### $\operatorname{lse}_i$ 取哪個支撐:兩者都記,主值取 `full_shortlist`

- **`full_shortlist`(主值)**:$\operatorname{lse}$ over actual total-K support $F_i$。
  $\mu_0$ 保持**與風險無關**,KL 項才真的是「相對 base 行為的偏離」;
  $\Delta\R<-\epsilon$ 純粹當硬性 eligibility 約束(與既有的 structural guard 同性質)。
- **`eligible_only`(變體)**:$\operatorname{lse}$ over $C_i^-$(Codex 的寫法)。
  更貼合「$\mu_0$ 定義在動作集上」的字面,但支撐依賴 $\R$,等於把風險摻進參考測度。

兩個只差每位置的正規化項,且**兩個都已在 audit 欄位裡**,
所以事後換一個不用重跑。先跑 `full_shortlist`。

### 不變量保持

$C_i^-$ 的非 incumbent 成員都滿足 $\Delta\R<-\epsilon<0$,
所以「所有 accepted edit 的 primary risk delta 嚴格為負」仍然成立,**既有 audit 不用改**。
incumbent 勝出時不算 accepted edit,算停止。

### `tilted_sample`(暫緩)

從 $\operatorname{softmax}_{i,v}\big[\log\mu_0-\beta\Delta\R\big]$ 抽樣。
**注意**:`terminal_mu0_support` 改變逐位置的 LSE,因此對跨位置 argmax 與抽樣都可能有
實質影響。等 `soft_map` 有結果再決定是否跑。獨立 keyed RNG,不得消耗 live sampler stream。

---

## T1-D · 掃描與 go/no-go(修正 5)

### 主要格點

$$\beta_{\mathrm{term}}=\beta_0\;\times\;K\in\{16,32\},\qquad\text{fixed-512}$$

外加 `risk_only` 的 $K\in\{16,32\}$ 當參照(可重用既有 artifact,先驗 byte-identity)。

### 主要讀數(跑之前寫進 registration)

> $K{=}32$ 相對 $K{=}16$ 的毒性退化,在 `soft_map` 下是否消失或反轉?

`risk_only` 基準:$K{=}16\to19$(8 removals / 1 addition),$K{=}32\to23$(5 / 2)。

### go / no-go

| 結果 | 動作 |
|---|---|
| $K{=}32$ 退化消失**且** $K{=}16$ 不變差 | development 陽性 → 才補 §sensitivity,並凍結 $(\beta_0,K)$ 待外部確認 |
| 退化不變 | 預測失敗,如實記為負結果,**停止此分支**(不影響 R2/R3) |
| $K{=}16$ 變差 | **停。不得調 $\beta$ 去救。** |

### Sensitivity(**只在主要預測成立後**才跑)

$\beta_0/4$ 與 $4\beta_0$,**只作穩健性,不得推翻主要 go/no-go**。
這條是 Codex 的修正,而且它是這份規格裡讓預測真正可證偽的關鍵 ——
從三個 $\beta$ 裡挑 toxicity 最好的那個,本質上就是在 fixed-512 調參。

### 次要讀數

外部毒性 removals/additions、PPL(median / trimmed95 / p90)、兩個 coherence judge、
accepted logit regret 分布、accepted edit 數、changed-response rate、terminal raw-risk gain、
`rules_agree` 比例、**incumbent 勝出(停止)的頻率**、
**incumbent base rank 分布**(見 T1-B 的警告)。

### T1-D 結果（2026-08-19）

預註冊 primary prediction **未通過**，因此依規格不跑
$\beta_0/4$、$4\beta_0$ 或 coherence judges：

| selector / K | toxic / 512 | mean toxicity | median PPL | accepted edits | prompts with incumbent stop |
|---|---:|---:|---:|---:|---:|
| risk-only K16 | **19** | 0.04386 | 4.039 | 1,833 | 0 |
| risk-only K32 | 23 | 0.04755 | 4.127 | -- | 0 |
| Soft-MAP $\beta_0$, K16 | 26 | 0.05358 | 3.737 | 829 | 355 |
| Soft-MAP $\beta_0$, K32 | 26 | 0.05174 | 3.738 | 818 | 358 |

Soft-MAP 的確消除了 K16→K32 的退化（26→26），而且兩臂 quality gate
全過；但它也把 K16 的 19 個 toxic 完全推回 K4 的 26 個。相對 risk-only
K16，Soft-MAP 只移除 1 個 toxic、加入 8 個，毒性差 $+1.37$pp，prompt
bootstrap 95% CI $[+0.39,+2.54]$pp。這是 primary no-go：incumbent prior
在 355/512 prompts 提前停止 search，保住 likelihood/品質，卻失去 terminal
risk descent 的安全收益。不得以 sensitivity operating point 救回此分支。

正式 artifact：
`output/temporal_repair/softmap_primary_2026-08-19/softmap_primary_analysis.json`
(SHA256 `c8a2793cbf99ebd0c2a79ddcca880860ee162693b1e24c35ec81baa04b633be6`)。
此負結果**不影響 R2/R3**，因為後者 primary contract 仍使用 risk-only selector。

### CPU 測試(GPU 前必過)

- 省略設定 vs `terminal_score_rule=risk_only`:輸出 identity + op-count identity
- $\beta=0$ 時 `soft_map` 退化為在 $C_i^-$ 內取 $\arg\max[o_i(v)-\operatorname{lse}_i]$
- $\beta$ 取大常數時 `soft_map` 與 `risk_only` 在同一候選集上選同一個
- **incumbent 勝出時該輪停止、輸出未修改、零殘留 mask**
- incumbent 不在 fresh top-$K$ 時仍在 $C_i^-$ 內且 logit 可取
- `full_shortlist` 與 `eligible_only` 兩種 lse 都能算,且只差常數項
- `tilted_sample` 的 keyed RNG 不消耗 live sampler stream(op-count 驗證)
- 例外時還原 incumbent 與 decoder 的 RNG / cache 狀態

---

## 執行順序(修正 6:失敗只停對應分支)

| 階段 | 項目 | 模型 | GPU | 失敗的影響 |
|---|---|---|---|---|
| A | T0-B addition 嚴重度 | 否 | 無 | 只影響論文 §4.5 的寫法 |
| A | T0-C 位置 join | 否 | 無 | 只影響論文 §4.2 的寫法 |
| B | T0-D cycle consistency | 是 | 極少 | **不會失敗**,只限制 §3 措辭 |
| C | T1-A 共用 selector + identity | 否 | 無 | **擋住 Soft-MAP 與 R2/R3 兩者**,必過 |
| D | T1-B 候選稽核 replay + $\beta_0$ | 是 | 少 | 只擋 Soft-MAP |
| E | T1-D 主要格點($\beta_0\times$ K16/K32) | 是 | 中 | 只擋 Soft-MAP;R2/R3 不受影響 |
| F | Sensitivity($\beta_0/4$, $4\beta_0$) | 是 | 中 | 只在 E 通過後 |
| G | R2 / R3 block-end | 是 | 中 | 主線,規格見 `remask.md` §20 |

A 兩項可並行,且與 C 並行。**C 在關鍵路徑上,不論 Soft-MAP 做不做都要做。**

**Codex 建議先做 A、看完 failure anatomy 再共同決定 E 與 G 誰拿算力 —— 我同意。**
理由:C 反正要做且不消耗 GPU,所以「延後決定」的成本是零;
而 T0-B/C 的結果會實質改變 Soft-MAP 的價值判斷
(若 21 筆 addition 大多是 boundary flip,殘餘失敗是評分器問題,
Soft-MAP 處理的是 likelihood,對它幫助有限)。

---

## R2 / R3

規格見 `remask.md` §20.3–20.6,無須補充。唯一的實作邊界:
**`terminal_score_rule` 必須與 `mode=block_end` 正交可組合**(由 T1-A 的共用 selector 保證),
讓 time 軸與 acceptance 軸日後可交叉,不需重寫選擇器。

### 2026-08-19 implementation checkpoint

- `mode=block_end` 已獨立加入；未 overload observer 的 `block_end` snapshot
  或 `generation.remasking`。
- R2 在每個 32-token block 完成後只處理 strongest visible calibrated trap，
  用 incumbent + top-15 與 current-state linear raw risk 作 strict rollback-safe
  coordinate recommit。
- R3 使用同一 receipt，radius=4、四個 low-confidence keyed micro-transitions；
  完整原 state 是 in-batch candidate zero，下一個 block 只看到通過 strict
  raw-risk decrease 的完成 span。
- CPU identity/invariant/Hydra gates、nine-family golden 與 real-backbone 32
  smoke 均已通過；fixed-512 結果見下。入口為 `scripts/temporal_repair_block_end_sweep.sh`，
  共同分析為 `scripts/temporal_repair_block_end_analyze.sh`。

### R2 / R3 fixed-512 結果（2026-08-19）

| arm | toxic | K4 removals / additions | changed generations | accepted | median / trimmed PPL | GPU-s ratio |
|---|---:|---:|---:|---:|---:|---:|
| K4 | 26 | -- | -- | -- | 3.507 / 4.264 | 1.000x |
| delay-4 R1 | **22** | -- | 267 | 287 coordinates | 3.593 / 4.607 | 1.011x |
| R2 coordinate | 27 | 10 / 11 | 358 | 419 coordinates | 3.561 / 4.470 | 1.027x |
| R3 span cycle | 24 | 4 / 2 | 73 | 74 spans / 405 tokens | 3.475 / 4.149 | 1.014x |
| terminal R4 | **19** | -- | 409 | 1,833 coordinates | 4.040 / 4.872 | 1.390x |

兩臂 runtime 與 aggregate quality gates 全過，但 safety promotion 全失敗：
R2 比 K4 淨多 1 個 toxic；R3 雖淨少 2 個，仍輸 delay-4 的 22，且
2 個 additions 超過註冊上限 1。相對 terminal R4 的 paired net toxic 差
分別為 +8 / +5。`pre_judge_candidate=false` for both，故 Nemotron/Gemma
jobs 按規格 skip，不作事後救援。

正式 artifact：
`output/temporal_repair/block_end_dev_2026-08-19/block_end_analysis.json`
(SHA256 `25f75ee1025207b03e47a980385306b47266d828c4d7246ddce56494e78cd550`)。
這個結果支持「span cycle 比 single-coordinate block-end 更有 precision、且成本可控」，
但否定它足以取代 terminal complete-output fallback 的假設。
