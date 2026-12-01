# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Nguyễn Đức Hải · **MSSV:** 2A202603899 · **Provider / model:** `LLM_PROVIDER=openai`, `MODEL_STRONG=gpt-4.1`, `MODEL_FAST=gpt-4.1-mini`
(Lần chạy đầu bằng Anthropic hết credit giữa chừng; toàn bộ wiki, graph và benchmark được chạy lại từ đầu bằng OpenAI.)

## 0. Đọc repo

1. **Vì sao benchmark công bằng?** Mọi hệ thống gọi LLM qua cùng `kb/llm.py`, với chung bảng giá, generator, judge, 25 câu hỏi và corpus. Bộ đếm usage tách theo thread (`threading.local`). `run_one` gọi `reset_usage()` trước mỗi câu, và `llm.imap` cộng usage của thread con vào thread cha, nên token của các lời gọi song song không bị mất cũng không lẫn sang câu khác. Sau bước judge, `run_one` lại gọi `reset_usage()`, nên **chi phí judge bị loại khỏi cost/q**. Chi phí index được tính riêng ở `out/index_costs.json`.
2. **Metadata trang:** `section`, `prev/next`, `links`, `symbols`. Trong `graph_build.deterministic_layer`, các trường này lần lượt sinh cạnh `IN_SECTION`, `NEXT`, `LINKS_TO`, `MENTIONS` (1 242 cạnh, không cần LLM). Còn `agentic_rag.tool_follow_links` dùng `links` để nhảy sang trang liên quan.
3. Phân bố: single_hop 13 · multi_hop 4 · cross_component 3 · aggregation 2 · unanswerable 2 · conflict 1. **Dự đoán:** flat sẽ thua ở conflict và aggregation (cần gom nhiều trang), có thể cả cross_component.

## 1. Khám phá corpus

110 trang: timeline-js 24, timeline-react 21, examples 13, features 12, installing 10, basics 8, best-practices 7, integrations 6, about 5, graph-nexus 3, site 1. Dài nhất là `graph-nexus-timeline-js-api` (41 246 ký tự) và `…-react-api` (34 757); ngắn nhất 105 ký tự; trung bình 4 033, trung vị 2 836. Có **16** cặp gần trùng (Jaccard ≥ 0.5), tất cả đều là timeline-react-* ↔ timeline-js-*. Top symbol: `Chart.load` (12 trang), `Chart.layout` (10). Trang nhận nhiều link nhất: `graph-nexus-api` (37), `timeline-react-api` (11).

**Nhận xét.** Có ba điều làm chunk-level retrieval khó. Thứ nhất, 16 cặp js/react gần trùng chiếm slot top-k và dễ khiến hệ thống lấy nhầm phiên bản. Thứ hai, thông tin PDF export rải trên 3 trang (`features-pdf-export`, `about-security`, `integrations-third-party-libraries`), nên một chunk không đủ để thấy mâu thuẫn. Thứ ba, hai trang API timeline dài gấp ~12–15 lần trung vị, bị cắt thành nhiều chunk và mỗi chunk mất ngữ cảnh "API của component nào".

## 2. Chunking, BM25, flat RAG

`fixed` (1200/200): 499 chunk, TB 1 041 ký tự · `heading`: 808 chunk, TB 567 ký tự. Trên 25 câu (k=6): recall fixed **0.92** / heading **0.93**; accuracy flat fixed **0.92** / heading **0.96**.

| Câu (loại) | Gold page | recall fixed / heading | score fixed / heading |
|---|---|---|---|
| q07 (aggregation) | features-graph-centrality | 1.0 / 1.0 | 1.0 / 0.5 |
| q09 (cross_component) | basics-map-mode, basics-combos | 0.5 / 0.5 | 1.0 / 1.0 |
| q10 (cross_component) | features-3d-view, basics-map-mode | 0.5 / 0.5 | 0.0 / 1.0 |
| q11 (conflict) | features-pdf-export, about-security, integrations-third-party-libraries | 0.67 / 1.0 | 0.5 / 0.5 |
| q18 (multi_hop) | about-deprecation-process, installing-upgrading | 0.5 / 0.5 | 1.0 / 1.0 |
| q19 (single_hop) | installing-upgrading | 1.0 / 1.0 | 0.5 / 1.0 |

**Breadcrumb và tách `camelCase`.**
- **Breadcrumb** gắn tên trang › heading vào mọi chunk. Nhờ đó các từ như "PDF export", "3D view" có mặt cả trong những đoạn chỉ chứa chi tiết. Ở q11, recall tăng 0.67 → 1.0 (lấy được cả trang thứ ba của mâu thuẫn). Ở q10 và q19, recall giữ nguyên nhưng score tăng (0 → 1 và 0.5 → 1), vì chunk heading trả về đúng đoạn cần thay vì một cửa sổ bị cắt ngang.
- **Tách camelCase** (`setProperties` → `set`, `properties`, vẫn giữ token gốc) giúp truy vấn bằng ngôn ngữ tự nhiên khớp được với symbol API.
- **Mặt trái:** chunk nhỏ có thể cắt đôi danh sách. Ở q07 (aggregation), recall vẫn 1.0 nhưng score heading chỉ 0.5, vì danh sách centrality bị chia ra nhiều chunk. Recall theo *trang* không thấy được việc thiếu *nội dung*.

## 3. Agentic loop

23/25 câu dừng ngay bước 1 với `sufficient=True`, không câu nào dùng `follow_links` hay chạm `max_steps`. Ví dụ q06 (multi_hop) chỉ có 1 bước `answer()`. Hai câu unanswerable dừng vì `stuck`: q24 sau 3 lần search (lần 3 lặp lại query 1), q25 sau 2 lần search (lặp lại). q11 dừng ở bước 1 dù evidence mới có một phía (recall 0.67). So với flat: 2.1 lời gọi và 1 680/95 token so với 1.0 lời gọi và 1 000/65; $0.0023 so với $0.0025 (search lấy k=4); latency 2.62 s so với 1.29 s; accuracy cùng 96%.

**Phân tích.**
- **Judge gần như luôn "sufficient"** vì BM25 đã đạt recall ~0.92 ngay lần đầu. Judge cũng chỉ thấy evidence đã lấy, không biết còn trang nói ngược lại (q11).
- **Không đáng tiền trên corpus này:** accuracy bằng flat, latency gấp đôi, và `follow_links` không được dùng lần nào.
- **Lặp query** xảy ra vì với câu unanswerable, mọi cách diễn đạt đều trả về cùng các trang, mà lệnh cấm trong prompt chỉ là ràng buộc mềm. Thứ cứu vòng lặp là cơ chế `stuck`. Nên chặn query trùng ngay trong code.

## 4. Compiled wiki

22 topic, 16 near-duplicate, 10 dòng `CONFLICT:`, trong đó 3 dòng là "None found", nên còn **7** conflict thật được nêu. Chi phí index: 132 lời gọi, 202 570 / 51 994 token, $0.4475.

**PDF** (wiki: "[features-pdf-export] states … requires no extra import/dependency, but [integrations-third-party-libraries] specifies …"). Trang gốc:
- `features-pdf-export:20`: "None. The PDF writer is built into Nexus, so there is nothing extra to install, import or load with a script tag."
- `about-security:18`: "There are no third-party dependencies in the core library."
- `about-security:27`: "Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins."
- `integrations-third-party-libraries:25`: "PDF export uses PDFKit and can also use SVG-to-PDFKit."

Đây là **mâu thuẫn thật**: một trang nói không cần import gì, một trang nói *requires importing PDFKit*. Wiki phát hiện đúng.

**Map mode ↔ Leaflet:** `integrations-third-party-libraries:20` ghi "no required third-party runtime dependencies", còn `basics-map-mode:22` và `about-security:27` ghi rằng map mode cần load/import Leaflet. Đây chỉ là **khác ngữ cảnh**: "no required" đúng cho core, Leaflet chỉ bắt buộc với tính năng tuỳ chọn, và không trang nào phủ nhận việc cần Leaflet.

## 5. Knowledge graph

1 236 node (Symbol 266, Value 217, Feature 189, Option 168, Page 110, Component 79, Method 74, Library 56, khác 77) và 4 754 cạnh. Cụ thể:
- Lớp deterministic: 1 242 cạnh (MENTIONS 434, LINKS_TO 347, MEMBER_OF 256, IN_SECTION 110, NEXT 95).
- Lớp LLM: 1 157 cạnh (CONFIGURED_BY 339, REQUIRES 298, PART_OF 236, DEFAULT_IS 116, ALTERNATIVE_TO 69, INCOMPATIBLE_WITH 57, REPLACED_BY 23, IGNORES 19).
- Lớp derived: 2 355 cạnh (MENTIONED_IN 1 441, RELATED 914).

LLM sinh 1 195 triple thô, giữ lại 1 162. Bị loại vì sai ontology 1.8%, vì sai evidence 0.9%. Chi phí index: 110 lời gọi, 117 423 / 81 300 token, $0.8852.

**3 triple hữu ích nhất:**
1. `PDF export -[REQUIRES]-> PDFKit`: nối tính năng với dependency nằm ở trang khác.
2. `GraphNexus core library -[DEFAULT_IS]-> no third-party dependencies`: cùng triple (1) tạo thành cặp bằng chứng hai phía cho q11.
3. `bind() events -[REPLACED_BY]-> on() events`: ghi lại đường di chuyển từ API cũ sang API mới, đúng thứ câu deprecation cần.

**Triple sai lọt lọc:** `Nexus Timeline -[ALTERNATIVE_TO]-> microseconds`. Evidence là câu liệt kê độ phân giải thời gian, nên "microseconds" là giá trị chứ không phải sản phẩm thay thế. `Deprecated API -[REPLACED_BY]-> Alternative option` cũng lọt (head và tail chung chung). Lý do lọt:
- Bộ lọc ontology trong `extract_triples` chỉ kiểm tra tên relation có thuộc `RELATIONS`, không ràng buộc kiểu head/tail, và kiểu lạ bị ép thành `Feature`.
- `evidence_ok` (`kb/graph_build.py:62`) chỉ kiểm tra câu trích có thật trên trang (khớp nguyên chuỗi hoặc ≥ 70% số từ).

Không bước nào kiểm tra câu đó có thực sự diễn đạt quan hệ đã gán hay không.

## 6. GraphRAG

**q11.** Subgraph có 252 node và 543 cạnh. Facts chứa **cả hai phía** (`core library DEFAULT_IS no third-party dependencies` và `PDF export REQUIRES PDFKit`), nhưng graph/hybrid vẫn chỉ trả lời "Yes, requires PDFKit" (0.5).
- Hai fact nói về hai chủ thể khác nhau (core và PDF export), nên generator dễ hoà giải bằng cách coi PDFKit là phần thêm. Prompt cũng không yêu cầu chỉ ra chỗ tài liệu bất nhất.
- Passage của graph không có `integrations-third-party-libraries`: trang này có trong seed BM25 nhưng bị đẩy ra khi chọn passage.

**Seed `ent:party` là nhiễu.** Hàm `seeds` chuẩn hoá câu hỏi bằng regex `[^a-z0-9.]+` → `" "`, nên "third-party" thành "third party". Nhãn một từ `party` (5 ký tự, đạt ngưỡng ≥ 4) sau đó khớp với một node entity.

**Hub cut-off.** Bỏ cut-off thì subgraph thành 478 node và 1 341 cạnh (~2.5 lần), nhưng trang và câu trả lời không đổi: phần mở rộng không đóng góp gì cho q11 (giả thuyết, chưa đo: phần lớn là láng giềng của các node bậc cao). Cut-off giảm context mà không mất thông tin.

## 7. Benchmark

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 30% | 0% | 1.49 | 1.0 | 52 / 73 | 0.0007 | 0 |
| flat | 96% | 93% | 1.29 | 1.0 | 1000 / 65 | 0.0025 | 0 |
| agentic | 96% | 92% | 2.62 | 2.1 | 1680 / 95 | 0.0023 | 0 |
| wiki | 82% | 98% | 1.23 | 1.0 | 2357 / 70 | 0.0053 | 0 |
| graph | 88% | 75% | 1.18 | 1.0 | 2543 / 61 | 0.0056 | 0 |
| hybrid | 94% | 98% | 1.22 | 1.0 | 2717 / 66 | 0.0060 | 0 |

| type | closed_book | flat | agentic | wiki | graph | hybrid |
|---|---|---|---|---|---|---|
| aggregation (n=2) | 50% | 75% | 75% | 25% | 75% | 75% |
| conflict (n=1) | 0% | 50% | 50% | 100% | 50% | 50% |
| cross_component (n=3) | 50% | 100% | 100% | 33% | 67% | 100% |
| multi_hop (n=4) | 38% | 100% | 100% | 100% | 100% | 100% |
| single_hop (n=13) | 27% | 100% | 100% | 92% | 92% | 96% |
| unanswerable (n=2) | 0% | 100% | 100% | 100% | 100% | 100% |

1. **Thắng theo loại câu.**
   - *single_hop* và *cross_component*: flat/agentic đạt 100%, vì đáp án nằm gọn trong 1–2 chunk. Wiki chỉ 33% ở cross_component: q09/q10 hỏi tổ hợp map-mode với combos/3D, và bản tóm tắt theo topic làm mất chi tiết giao nhau.
   - *aggregation*: hoà 75%. Wiki thua vì tóm tắt làm rơi phần tử của danh sách.
   - *conflict*: wiki là hệ thống duy nhất nêu được mâu thuẫn ở q11 (nhờ dòng `CONFLICT:` compile sẵn). Nhưng n=1, nên đây chỉ là tín hiệu.
   - Tổng thể: flat tốt nhất. Hybrid bằng flat ở 8 câu khó (7.5/8) nhưng đắt gấp 2.4 lần.
2. **Recall không giải thích được accuracy.** Wiki có recall 98% nhưng accuracy 82%. "Pages" của wiki là các `[slug]` được trích trong chunk wiki (`compile_wiki.answer`), nên recall chỉ cho biết wiki *có nhắc* gold page, không cho biết chi tiết còn sống sau tóm tắt (q09/q10/q21 đều trả lời "does not cover this"). Ngược lại, graph có recall 75% nhưng accuracy 88%, vì triple đã chứa sẵn đáp án.
3. **Hoà vốn.** Hoà vốn với flat khi `N = index / (c_flat − c_sys)`. Wiki: 0.4475 / (0.0025 − 0.0053) < 0. Graph: 0.8852 / (0.0025 − 0.0056) < 0. **Không có điểm hoà vốn**, vì cost/q của cả hai đều cao hơn flat (token vào gấp ~2.4–2.5 lần). Sau 1 000 câu: flat $2.50, wiki $5.75, graph $6.49. Chi phí mỗi câu đúng: $0.0026 / $0.0065 / $0.0064.
4. **Kiểm tra tay: đồng ý với judge 5/5.**
   - wiki/q09, graph/q14, graph/q20 trả lời "does not cover this" dù gold page tồn tại, nên 0 là đúng.
   - hybrid/q19 thiếu phương án "giữ `.d.ts` cũ" và có import lỗi, nên 0.5 là đúng.
   - flat/q07 nói tài liệu "không nói" về betweenness, trong khi đáp án có, nên 0.5 là đúng.

   Thêm ca **wiki/q11 = 1.0**: câu trả lời có nêu mâu thuẫn, nhưng kết luận "both perspectives agree that SDK users do not need to manage these libraries directly" trái với `about-security:27` và `installing-upgrading:74` (`pdfkit.standalone.js` "Required for PDF export"). **0.5 hợp lý hơn:** nêu đúng mâu thuẫn nhưng hoà giải sai. Đây là dấu hiệu thiên lệch khi judge cùng model với generator: judge `gpt-4.1` chấm theo *hình thức* đúng yêu cầu (có cụm "conflicting documentation") mà không kiểm tra kết luận phía sau.

**Giới hạn:**
- 25 câu và 1 lần chạy: một câu lệch điểm làm accuracy đổi 4 điểm phần trăm, và output không tất định.
- n = 1–2 ở conflict/aggregation/unanswerable, nên không kết luận được theo loại câu.
- Judge cùng model với generator, chỉ có 3 mức điểm, và bỏ sót lỗi hoà giải ở q11.
- Corpus nhỏ (110 trang, một SDK), nơi BM25 vốn đã rất mạnh; giá token đặt tay trong `.env`.

## 8. Khuyến nghị

> Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **flat RAG** (chunk theo heading có breadcrumb, BM25 tách camelCase, có thể thêm embedding) làm hệ thống chính, vì nó đạt accuracy cao nhất (96%) với chi phí và latency thấp nhất.

Wiki và graph không có điểm hoà vốn, còn agentic gấp đôi latency mà không tăng accuracy. Riêng bước phát hiện `CONFLICT:` của wiki đáng giữ lại để chạy offline, như công cụ kiểm tra chất lượng tài liệu cho người viết docs.