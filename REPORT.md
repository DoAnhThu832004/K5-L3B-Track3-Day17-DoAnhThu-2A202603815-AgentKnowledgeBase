# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Đỗ Anh Thư · **MSSV:** 2A202603815 · **Provider / model:** `LLM_PROVIDER=openai` (endpoint DeepSeek), `MODEL_STRONG=deepseek-chat`, `MODEL_FAST=deepseek-chat`

## 0. Đọc repo (mục 0.1)

1. **Vì sao benchmark công bằng?** Tất cả các hệ thống đều đi qua cùng một hàm `llm.chat()`, tức là cùng provider, cùng model và cùng `max_tokens`. Câu trả lời cuối cùng của mọi hệ cũng đều do `flat_rag.generate()` sinh ra với cùng một system prompt, nên thứ duy nhất khác nhau giữa các hệ là *context* đưa vào. Lời gọi LLM được cache theo hash của (model, system, prompt, max_tokens). Khi trúng cache, code vẫn cộng lại số token và latency của lần gọi gốc, nên chạy lại không làm hệ nào trông "rẻ" hay "nhanh" hơn thật.
   Về token khi chạy song song: bộ đếm `Usage` là thread-local. Benchmark chạy mỗi câu hỏi trong một thread và gọi `reset_usage()` trước và sau mỗi câu, nên số liệu giữa các câu không lẫn vào nhau; token của judge cũng được tách riêng. Khi một bước tự chạy song song bằng `llm.imap/pmap` (như enrich wiki hay trích triple), mỗi worker đếm riêng rồi `_merge()` vào bộ đếm của thread cha, có khoá `_lock` bảo vệ.
2. **Metadata của một trang:** `url, title, section, prev, next, links, symbols`, cộng thêm `slug` (lấy từ tên file) và `markdown`. Tôi thấy chúng được dùng như sau: `section` dùng để dedup giữa các section khác nhau (Part 4) và làm cạnh `IN_SECTION` (Part 5); `next` thành cạnh `NEXT` (Part 5) và được liệt kê trong `follow_links` (Part 3); `links` dùng cho `follow_links` (Part 3) và cạnh `LINKS_TO` (Part 5); `symbols` sinh ra các cạnh `MENTIONS`, `MEMBER_OF`, `RELATED` (Part 5) và dùng để chọn seed (Part 6). Riêng `prev` được lưu nhưng tôi không thấy chỗ nào trong code dùng tới.
3. **Loại câu hỏi:** single_hop 13, multi_hop 4, cross_component 3, aggregation 2, unanswerable 2, conflict 1. Dự đoán của tôi trước khi chạy: flat RAG sẽ dễ thua ở conflict, multi_hop, cross_component và aggregation. Lý do là flat RAG chỉ tìm BM25 một lần rồi lấy top-6 chunk, nên khó gom đủ dữ kiện nằm rải ở nhiều trang (nhất là khi các trang gần trùng như timeline-js và timeline-react chiếm chỗ), dễ thiếu mảnh ghép hoặc chỉ nhìn thấy một phía của mâu thuẫn. Kết quả thực tế ở mục 7 cho thấy tôi chỉ đoán đúng một phần.

## 1. Khám phá corpus

| Section | Số trang |
|---|---|
| timeline-js | 24 |
| timeline-react | 21 |
| examples | 13 |
| features | 12 |
| installing | 10 |
| basics | 8 |
| best-practices | 7 |
| integrations | 6 |
| about | 5 |
| graph-nexus | 3 |
| site | 1 |

Corpus có 110 trang, khoảng 444K ký tự. Trang dài nhất là `graph-nexus-timeline-js-api` (41 246 ký tự), ngắn nhất là `examples-teammessages` (chỉ 105 ký tự). Tôi tìm được **16 cặp trang gần trùng**, và tất cả đều là `timeline-react-*` trùng với `timeline-js-*` (Jaccard trên 5-shingle ≥ 0.5). Các symbol xuất hiện nhiều nhất là `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8), rồi đến `Chart.expand`, `Chart.merge`, `Chart.options` (mỗi cái 6 trang).

Theo tôi có bốn đặc điểm làm chunk-level retrieval khó trên corpus này. Thứ nhất, 45/110 trang là hai bản gần giống nhau của tài liệu Timeline (JS và React), nên top-k rất dễ bị bản sao chiếm chỗ. Thứ hai, thông tin rải trên nhiều trang: 9/25 câu hỏi có từ 2 gold page trở lên, và có những sự thật lại nằm ở trang "phụ", ví dụ chuyện PDF export phụ thuộc PDFKit được ghi ở trang Security và Third-party Libraries chứ không phải ở trang PDF Export. Thứ ba, 76/110 trang không có symbol API nào, nên phần graph deterministic chỉ phủ được một phần corpus. Cuối cùng, độ dài trang chênh nhau tới khoảng 400 lần, nên chunk cố định vừa cắt vụn trang dài vừa gộp lung tung các trang ngắn.

## 2. Chunking, BM25, flat RAG

Tôi so hai cách chunk bằng cùng một retriever BM25 (không dùng embedding), đếm xem bao nhiêu gold page lọt vào top-6:

| Câu hỏi | Gold page | `fixed` top-6 có gold? | `heading` top-6 có gold? |
|---|---|---|---|
| q01 single_hop | integrations-webgl | 1/1 | 1/1 |
| q06 multi_hop | features-self-links, features-graph-centrality | 2/2 | 2/2 |
| q09 cross_component | basics-map-mode, basics-combos | 1/2 | 1/2 |
| q11 conflict | features-pdf-export, about-security, integrations-third-party-libraries | **2/3** | **3/3** |
| q14 cross_component | timeline-react-migration, timeline-js-migration | 2/2 | 2/2 |
| q18 multi_hop | about-deprecation-process, installing-upgrading | 1/2 | 1/2 |
| q23 multi_hop | about-performance, basics-combos, basics-layout-basics | 3/3 | 3/3 |
| **Tổng 23 câu có gold** | 34 gold page | **30/34 = 88%** | **31/34 = 91%** |

`fixed` tạo ra 499 chunk dài cố định 1200 ký tự; `heading` tạo ra 808 chunk, median 386 ký tự. Trên corpus này hai cách gần như hoà nhau. Khác biệt duy nhất nằm ở q11: khi chunk theo mục, câu "requires importing PDFKit" ở trang Security được giữ thành một chunk riêng, còn với `fixed` nó bị pha loãng trong một cửa sổ 1200 ký tự nên không lọt vào top-6.

**Vai trò của breadcrumb và tokenizer.** Breadcrumb (ví dụ "PDF Export > Dependencies") đưa tên trang và tên mục vào thẳng nội dung chunk. Nhờ vậy một đoạn rất ngắn như "None. The PDF writer is built in…" vẫn chứa cụm "PDF export" để BM25 khớp được, và generator cũng biết đoạn đó thuộc ngữ cảnh nào. Tokenizer thì tách tên API ra nhiều mảnh: `GraphNexus.webGLSupport()` thành `graphnexus.webglsupport, graphnexus, webglsupport, graph, nexus, web, gl, support`. Như vậy câu hỏi viết tự nhiên kiểu "check WebGL support" vẫn khớp được với tên symbol trong tài liệu, trong khi tên đầy đủ vẫn được giữ lại để khớp chính xác (token hiếm nên IDF cao).

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| q01 (WebGL support) | 1 | answer | (1) evidence từ lần search đầu đã đủ |
| Câu tôi tự đặt *(không thuộc 25 câu benchmark)*: "The Map Mode page refers readers to related guides. Which linked guide explains combos, and how do open combos behave in map mode?" | 4 | follow_links(basics-map-mode) → search("Combos guide open combos") → open_page(basics-combos) → answer | (1) judge thấy đủ ở bước 4 |
| q24 (giá license) | 4 | search ×4 (lần cuối không thêm được gì) | (3) hết `max_steps`, sufficient=False, hệ trả lời "The documentation does not cover this." |

Trong 25 câu benchmark, agentic dừng ngay ở bước 1 với 20 câu, cần 2 bước với 2 câu (q07 dùng `open_page`, q13 dùng `search`), và dùng đủ 4 bước với 3 câu (q02, q24, q25). Không câu nào dùng tới `follow_links`. Tôi nghĩ lý do là hầu hết câu hỏi đã nêu đúng tên API hoặc tính năng, nên lần search đầu tiên đã lấy được gold page (recall của heading là 91%). Vì vậy tôi đặt thêm một câu để thử `follow_links`. Kết quả khá thú vị: `follow_links` cho thấy trang Map Mode chỉ link tới API Index, CORS và Time Bar, không hề link tới Combos, nên agent phải tự chuyển sang `search` để tìm trang Combos.

**Chi phí so với flat** (trung bình mỗi câu): agentic dùng 2.44 lời gọi, 2266 token vào / 138 token ra, mất 2.59 s, tốn $0.00042; flat chỉ dùng 1 lời gọi, 1023 / 93 token, 1.15 s, $0.00021. Tức là agentic tốn khoảng 2.4× số lời gọi, 2.2× token vào, gấp đôi chi phí và 2.3× thời gian, nhưng accuracy vẫn chỉ bằng flat (96%). Phần tốn thêm dồn vào các câu khó hoặc không có câu trả lời (q02, q24, q25 đều dùng hết 4 bước). Với q24 và q25, việc judge báo `sufficient=False` lại trùng với việc hệ từ chối trả lời đúng, nên tín hiệu này có ích.

## 4. Compiled wiki

- Dòng `CONFLICT:` tôi lấy trong chủ đề `export` (nguyên văn): *"The PDF writer is built into Nexus with no extra dependency to install, import or load [graph-nexus-features-pdf-export] vs PDF export uses PDFKit and can also use SVG-to-PDFKit [graph-nexus-integrations-third-party-libraries], and using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins [graph-nexus-about-security]."*
  Tôi mở lại ba trang gốc để kiểm tra. `features-pdf-export` viết: "The PDF writer is built into Nexus, so there is nothing extra to install, import or load with a script tag." `about-security` viết: "Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins." `integrations-third-party-libraries` viết: "PDF export uses PDFKit and can also use SVG-to-PDFKit." Như vậy **mâu thuẫn là có thật**, và wiki trích đúng nguồn.
  Tuy nhiên không phải dòng CONFLICT nào cũng đúng. File `_lint.md` có 43 dòng, trong đó có dòng tự thừa nhận là không mâu thuẫn (chủ đề 3d-view: "these agree in count … no numeric disagreement"), và nhiều dòng chỉ là cùng một mâu thuẫn "không phụ thuộc vs phụ thuộc tuỳ chọn" lặp lại ở các chủ đề frameworks, getting-started, map-mode.
- Chi phí index wiki: **132 lời gọi**, 206 742 token vào / 70 501 token ra, 435.6 s thời gian LLM, $0.0733.

## 5. Knowledge graph

| Loại node / quan hệ | Số lượng | Lớp |
|---|---|---|
| Page / Section / Symbol / Object | 110 / 11 / 266 / 11 | deterministic |
| Feature / Option / Value / Component / Method / Library / Mode / Event | 195 / 163 / 103 / 92 / 65 / 63 / 39 / 34 | llm |
| MENTIONS / LINKS_TO / MEMBER_OF / IN_SECTION / NEXT | 434 / 347 / 256 / 110 / 95 | deterministic |
| REQUIRES / PART_OF / CONFIGURED_BY / DEFAULT_IS / ALTERNATIVE_TO / IGNORES / INCOMPATIBLE_WITH / REPLACED_BY | 323 / 223 / 216 / 86 / 62 / 55 / 41 / 13 | llm |
| MENTIONED_IN / RELATED | 1372 / 890 | derived |

Graph cuối cùng có 1152 node và 4523 cạnh. Bước trích triple tốn 110 lời gọi, 118 815 / 63 167 token, $0.0557.

- **Tỉ lệ triple bị loại:** trong 1026 triple thô mà LLM trả về, chỉ 3 triple (0.3%) bị loại vì sai ontology, 2 (0.2%) vì evidence không khớp trang, 2 (0.2%) vì trùng; còn lại 1019 triple (99.3%) được giữ.
- **3 triple tôi thấy hữu ích nhất:**
  - `view3d -[INCOMPATIBLE_WITH]-> map mode` [features-3d-view], evidence "Map mode is always 2D: `view3d` is ignored while a map is shown." Triple này trả lời thẳng câu q10.
  - `level -[INCOMPATIBLE_WITH]-> top` [basics-layout-basics], evidence "If both are specified, `level` is used."
  - `Alpha features -[INCOMPATIBLE_WITH]-> production environment` [about-alpha-beta-features], evidence "We do not support Alpha features in a production environment."
- **Một triple sai lọt qua bộ lọc:** `PDF export -[REQUIRES]-> map mode` [examples-projecttimeline], với evidence "Click a person to focus their work." Câu trích này có thật trên trang nên `evidence_ok` (khớp chuỗi con hoặc ≥ 70% từ trùng) cho qua, nhưng nó chẳng liên quan gì đến PDF hay map mode. Vấn đề là bộ lọc chỉ kiểm tra *câu trích có nằm trong trang hay không*, chứ không kiểm tra *câu trích có thật sự chứng minh triple hay không*. Cùng trang này còn sinh ra `map mode -[ALTERNATIVE_TO]-> 3D view` và `selfLinks -[DEFAULT_IS]-> true` với evidence "Bars are tasks, arrows are hand-offs.". Vì vậy tỉ lệ loại thấp (0.5%) không có nghĩa là triple chính xác. Một cách sửa rẻ mà tôi nghĩ tới là bắt buộc evidence phải chứa ít nhất một phần tên của head hoặc tail.

## 6. GraphRAG

- **q11** ("Does PDF export in Nexus require any third-party library?"): seed gồm `ent:pdf export`, `ent:nexus` và 3 trang từ BM25 (`integrations-third-party-libraries`, `about-security`, `basics-architecture`). Mở rộng 2 hop cho ra subgraph 221 node, 488 cạnh, chạm tới 54 trang, trong đó có đủ 3 gold page. Sáu trang được đưa vào context là `graph-nexus`, `features-pdf-export`, `about-security`, `installing-…-plain-javascript`, `integrations-neo4j-tutorial`, `integrations-third-party-libraries`, tức là đủ 3/3 gold. Top-6 của flat cũng có đủ 3/3 gold (cùng với `basics-architecture`, `graph-nexus`, `features-chart-export`).
  Dù vậy flat, graph và hybrid đều chỉ được 0.5 (judge nhận xét: "picks one side without flagging the contradiction"), còn wiki được 1.0. Điều tôi rút ra là có đúng trang trong context vẫn chưa đủ: model chỉ nêu ra mâu thuẫn khi nó đã được tổng hợp sẵn, như dòng CONFLICT trong wiki. Ngoài ra context của graph còn lẫn triple rác `PDF export -[REQUIRES]-> map mode` (đã nói ở mục 5).
- **Thử bỏ hub cut-off** (đặt HUB_DEGREE = ∞, hops = 2):

| Câu | có cut-off (node/cạnh) | không cut-off (node/cạnh) | context token có / không |
|---|---|---|---|
| q11 | 221 / 488 | 444 / 1214 | 2557 / 2557 |
| q06 | 263 / 539 | 565 / 1660 | 2279 / 2279 |
| q14 | 373 / 875 | 456 / 1481 | 2069 / 1827 |
| q17 | 275 / 618 | 613 / 1934 | 2655 / 2655 |
| q18 | 138 / 234 | 462 / 1325 | 2948 / 2948 |

Bỏ cut-off làm subgraph to lên gấp 2–3 lần, vì BFS đi xuyên qua các hub như `page:graph-nexus-api-signatures` (degree 213) hay `page:graph-nexus-api` (144). Nhưng context gần như không đổi, vì bước textualize luôn cắt ở `MAX_FACTS = 40` và `MAX_PAGES = 6`. Cái giá phải trả là thời gian duyệt lâu hơn và nguy cơ fact nhiễu chen vào top-40 (q14 là trường hợp context bị thay đổi). Tôi chưa chạy lại generator cho phiên bản không cut-off nên chưa đo được ảnh hưởng lên accuracy.

## 7. Benchmark

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 34% | 0% | 2.00 | 1.0 | 45 / 86 | 0.0001 | 0 |
| flat | 96% | 93% | 1.15 | 1.0 | 1023 / 93 | 0.0002 | 0 |
| agentic | 96% | 92% | 2.59 | 2.4 | 2266 / 138 | 0.0004 | 0 |
| wiki | 70% | 98% | 1.03 | 1.0 | 2682 / 67 | 0.0004 | 0 |
| graph | 78% | 88% | 1.17 | 1.0 | 2749 / 76 | 0.0005 | 0 |
| hybrid | 82% | 98% | 1.57 | 1.0 | 2905 / 72 | 0.0005 | 0 |

1. **Hệ nào thắng ở loại câu nào.** Flat và agentic thắng hoặc hoà ở mọi loại câu trừ conflict (single_hop, multi_hop, cross_component và unanswerable đều đạt 100%). Điều này khác với dự đoán ở mục 0.3 của tôi: flat không hề thua ở multi_hop hay cross_component, và ở aggregation thì mọi hệ có dùng retrieval đều bằng nhau (75%). Wiki là hệ duy nhất thắng ở **conflict** (q11 được 1.0, các hệ khác 0.5) nhờ dòng CONFLICT đã được biên dịch sẵn, nhưng lại thua nặng ở cross_component (17%: q09 và q10 đều 0), vì bài wiki tóm tắt làm mất những chi tiết cụ thể như "view3d bị bỏ qua khi bật map". Graph và hybrid chỉ đạt 69% trên nhóm multi_hop + cross_component + conflict, so với 94% của flat, nên không đạt điều kiện bonus. Ở câu aggregation q07, mọi hệ đều chỉ được 0.5 vì đều thiếu ý "betweenness có dùng hướng".
2. **Recall có giải thích được accuracy không?** Không hẳn. Wiki và hybrid có recall cao nhất (98%) nhưng accuracy lại thấp hơn flat (recall 93%). Tôi đếm được 7 trường hợp recall = 1 mà điểm = 0, và cả 7 đều là câu trả lời "The documentation does not cover this." trong khi context có đủ thông tin: q06, q09, q16 (wiki), q03, q10, q17 (hybrid) và q03 (graph). Theo tôi nguyên nhân là context của wiki, graph và hybrid dài hơn nhiều (khoảng 2.4–2.9K token so với khoảng 1K của flat) và nhiễu hơn (fact rời rạc, bài tóm tắt), nên generator, vốn được dặn "nếu context không có câu trả lời thì từ chối", dễ từ chối nhầm. Gold-page recall chỉ cho biết trang đúng có mặt trong context, chứ không cho biết đoạn đúng có mặt và đủ nổi bật hay không.
3. **Điểm hoà vốn.** Tôi tính số câu hoà vốn = chi phí index ÷ (chi phí/câu của hệ so sánh − chi phí/câu của hệ có index). Wiki so với flat: $0.0733 ÷ ($0.000209 − $0.000442), mẫu số **âm** (−$0.000233/câu). Graph so với flat: $0.0557 ÷ ($0.000209 − $0.000458) = $0.0557 ÷ (−$0.000249). Ngay cả khi so với agentic ($0.000423/câu), mẫu số của wiki (−$0.000020), graph (−$0.000036) và hybrid (−$0.000056) vẫn âm. Nghĩa là trên corpus này wiki và graph **không bao giờ hoà vốn**: có index rồi mà mỗi câu hỏi còn đắt hơn, vì context đưa vào generator dài hơn flat khoảng 2.5 lần. Index chỉ đáng tiền nếu nó đổi lại được độ chính xác ở một loại câu cụ thể, như wiki ở câu conflict.
4. **Kiểm tra tay 5 câu.** Tôi chọn 5 câu trải đều các hệ, có cả mức điểm 0 và 0.5. Với mỗi câu, tôi đọc câu trả lời và so với đáp án mẫu trước, rồi mới xem lý do của judge.

| Câu / hệ | Judge | Tôi chấm | Đồng ý? | Lý do của tôi |
|---|---|---|---|---|
| q11 / flat | 0.5 | 0.5 | [x] | Câu trả lời có nêu PDFKit nhưng bỏ qua việc trang PDF Export ghi "không cần cài gì thêm", tức là chọn một phía mà không chỉ ra mâu thuẫn. |
| q03 / graph | 0.0 | 0.0 | [x] | Trả lời "The documentation does not cover this.", trong khi tài liệu có ghi rõ layout mặc định là organic (force-directed). |
| q10 / wiki | 0.0 | 0.0 | [x] | Cũng từ chối trả lời, trong khi đáp án đơn giản là "không": map mode luôn 2D và `view3d` bị bỏ qua. |
| q07 / flat | 0.5 | 0.5 | [x] | Đúng phần PageRank và eigencentrality nhưng thiếu ý betweenness có dùng hướng, lại còn nói tài liệu không đề cập. Đúng một phần nên 0.5 là hợp lý. |
| q17 / hybrid | 0.0 | 0.0 | [x] | Từ chối trả lời, dù tài liệu có đủ thông tin: tính năng beta, vẫn triển khai production được, nhưng có thể gặp breaking change khi nâng cấp. |

Tôi đồng ý với judge **5/5**. Tuy vậy tôi thấy phép thử này còn nhẹ: 3/5 câu là kiểu từ chối nhầm, rất dễ chấm, còn những ca khó hơn như ranh giới giữa 0.5 và 1 thì 5 câu này chưa kiểm tra được. *(Câu hỏi, đáp án mẫu, câu trả lời và lý do của judge nằm ở cuối `out/report_data.md`.)*
Về thiên lệch: judge và generator cùng là `deepseek-chat`, nên judge có thể dễ dãi với cách diễn đạt và những lỗi mà chính nó hay mắc (self-preference). Thang 0/0.5/1 cũng khá thô: một câu thiếu một ý và một câu sai một nửa đều nhận 0.5 như nhau.

**Giới hạn của kết quả:** chỉ có 25 câu, trong đó conflict chỉ có 1 câu và aggregation có 2 câu, nên phần trăm theo loại câu rất nhiễu. Mỗi hệ chỉ chạy một lần (nhờ cache), nên tôi không đo được phương sai. Giá token là giá thật, tôi tự điền theo bảng giá giờ thấp điểm của DeepSeek V4.1-Flash ($0.15 / $0.60 cho 1M token), nhưng chưa tính giảm giá cache-hit và không tính chi phí judge. `context_tokens` chỉ là ước lượng theo 4 ký tự/token. Ngoài ra strong và fast dùng cùng một model, nên tôi chưa thấy được lợi ích của việc dùng model rẻ hơn cho bước judge retrieval.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **flat RAG với chunk theo heading và BM25 có tokenizer tách camelCase** làm mặc định, vì trên benchmark này nó đạt 96% accuracy với chi phí và latency thấp nhất ($0.0002/câu, 1.15 s)."*

Agentic không tăng được accuracy (vẫn 96%) mà tốn gấp đôi, nên tôi chỉ bật nó khi bước kiểm tra sufficiency báo thiếu, và dùng tín hiệu đó để quyết định từ chối trả lời (như q24, q25). Wiki và graph không bao giờ hoà vốn về chi phí, lại còn khiến generator từ chối nhầm khi context dài (7 ca recall = 1 mà điểm = 0). Dù vậy, lớp lint CONFLICT của wiki là thứ duy nhất trả lời đúng câu mâu thuẫn (q11), nên tôi sẽ giữ nó như một công cụ chạy offline để kiểm tra chất lượng tài liệu, hơn là dùng làm hệ hỏi đáp. Còn nếu muốn graph thực sự có ích thì trước hết phải siết lại bộ lọc evidence (mục 5).
