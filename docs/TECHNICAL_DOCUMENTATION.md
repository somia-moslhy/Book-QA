# التوثيق التقني لنظام BookQA

## 1. مقدمة وبنية النظام

يجيب BookQA عن أسئلة المستخدم اعتماداً على النص المستخرج من كتاب
*AI Engineering: Building Applications with Foundation Models* لـ Chip Huyen.
النظام يستخدم Retrieval-Augmented Generation (RAG): يسترجع مقاطع من الكتاب أولاً،
ثم يمررها إلى Language Model محلي لتوليد إجابة مرتبطة بذلك السياق.

التنفيذ مقسّم إلى طبقات واضحة:

| الطبقة | المسؤولية | الملفات الأساسية |
|---|---|---|
| Ingestion | قراءة نص PDF مع أرقام الصفحات، ورسم صورة صفحة | `text_extractor.py`, `pdf_renderer.py` |
| Indexing | تقسيم النص، إنشاء Embeddings، وتخزينها | `recursive_chunker.py`, `embedder.py`, `vector_store.py` |
| Retrieval | Semantic search وBM25 ودمج الترتيب | `search.py`, `hybrid.py` |
| RAG | اختيار السياق وبناء Prompt واستدعاء النموذج | `context.py`, `prompts.py`, `llm.py`, `pipeline.py` |
| UI | محادثة Streamlit، عرض الأدلة، وتجهيز موارد التطبيق | `app.py`, `ui/service.py` |

```mermaid
flowchart TD
    PDF["Local PDF"] --> EXTRACT["PyMuPDF: extract_book_text"]
    EXTRACT --> PAGES["Page text + page_number"]
    PAGES --> SPLIT["RecursiveCharacterTextSplitter"]
    SPLIT --> CHUNKS["Text chunks + chunk_id + parent_id"]
    CHUNKS --> EMBED["HuggingFaceEmbeddings: BAAI/bge-small-en-v1.5"]
    EMBED --> INDEX["Persistent Chroma collection"]

    QUESTION["Question"] --> CLIENT["Streamlit or CLI"]
    CLIENT --> PIPELINE["BookQAPipeline"]
    PIPELINE --> SEMANTIC["Chroma cosine search"]
    PIPELINE --> LEXICAL["Local BM25"]
    SEMANTIC --> FUSION["RRF"]
    LEXICAL --> FUSION
    FUSION --> FILTER["Semantic relevance / BM25 coverage"]
    FILTER --> CONTEXT["Bounded, page-labelled context"]
    CONTEXT --> PROMPT["GROUNDING_PROMPT"]
    PROMPT --> OLLAMA["ChatOllama: qwen3.5:2b"]
    OLLAMA --> RESPONSE["AnswerResult"]
    RESPONSE --> UIAUDIT["UI page-number matching"]
    UIAUDIT --> UI["Streamlit"]

    PDF --> RENDER["render_page"]
    RENDER --> PAGEIMAGE["Source page image"]
    PAGEIMAGE --> UI["Streamlit"]
```

## 2. إدخال PDF واستخراج النص

الدالة `extract_book_text` في
[`src/bookqa/ingestion/text_extractor.py`](../src/bookqa/ingestion/text_extractor.py)
تتحقق أولاً من وجود الملف، ثم تفتح PDF باستخدام `pymupdf.open`. تمر على الصفحات من
البداية إلى النهاية، وتستخدم `page.get_text("text").strip()` لاستخراج النص الأصلي،
وتسجل رقم الصفحة ابتداءً من 1.

الشكل الناتج لكل صفحة هو:

```python
{
    "page_number": 12,
    "text": "Text extracted from PDF page 12",
}
```

المحتوى يُحفظ بواسطة `scripts/extract_text.py` في
`data/processed/pages_text.json`. الكتاب المحدد يحتوي محلياً على 535 صفحة؛ في
النسخة المفحوصة كان 529 صفحة يحتوي على نص غير فارغ. الصفحات التي لا تحتوي على نص
لا تُملأ تلقائياً بـ OCR.

تم اختيار native text extraction لأن PDF الحالي يحتوي على نص قابل للاختيار. هذا
أبسط ويحافظ على النص دون كلفة أو أخطاء OCR. `get_text("text")` ليس محللاً دلالياً
للجداول ولا يضمن إعادة بناء تخطيط الصفحة بصرياً.

المقطع التالي يلخص طريقة الترقيم المستخدمة في المصدر:

```python
for page_number, page in enumerate(document, start=1):
    pages.append(
        {
            "page_number": page_number,
            "text": page.get_text("text").strip(),
        }
    )
```

## 3. دور PyMuPDF

يستخدم PyMuPDF، المستورد باسم `pymupdf`، في وظيفتين فعليتين:

1. استخراج النص وأرقام الصفحات في `extract_book_text`.
2. رسم صفحة إلى صورة في `render_page` داخل
   [`src/bookqa/ingestion/pdf_renderer.py`](../src/bookqa/ingestion/pdf_renderer.py).

تتحقق `render_page` من وجود PDF ورقم الصفحة وDPI، وتحول رقم الصفحة من ترقيم يبدأ
بـ 1 إلى فهرس PyMuPDF الذي يبدأ بصفحة 0. بعدها تنشئ RGB `Pixmap` وتعيده كـ
`numpy.ndarray`. الواجهة تستخدم هذه الوظيفة لعرض صورة صفحة مصدر.

الرسم لا يعني أن الصورة فُهمت أو أُضيفت إلى Retrieval. الصور المعروضة مساعدة
بصرية للمستخدم فقط.

## 4. NumPy وPillow وOpenCV

- **NumPy:** مستخدم فعلياً في `pdf_renderer.py`. يحول `pixmap.samples` إلى
  `uint8` array ثم يعيد تشكيلها إلى `(height, width, 3)` لقنوات RGB.
- **Pillow:** مستخدم في `scripts/image_experiment.py` عبر
  `Image.fromarray(image).save(...)` لحفظ صفحات مرسومة بصيغة PNG أثناء تجربة DPI.
- **OpenCV:** غير مستخدم في ملفات المصدر أو السكربتات الحالية، وغير موجود في
  dependencies الفعلية في `pyproject.toml`. لا توجد حالياً وظيفة OpenCV لمعالجة
  الصور.

## 5. استخراج الصور وكشف التكرار وOCR

لا يوجد في هذا checkout مسار لاستخراج الصور المضمنة من صفحات PDF، ولا duplicate
detection للصور، ولا OCR. `scripts/image_experiment.py` يرسم الصفحة كاملة بدقات
مختلفة ويحفظها؛ لا يستخرج الصور المضمنة. ملفات القرار/الخطة التي تتناول OCR لا
تجعل OCR جزءاً من التنفيذ الحالي.

هذه الحدود مهمة: مخطط RAG الحالي نصي. الرسوم البيانية والجداول ذات المحتوى
البصري لا تُفسر أو تُفهرس كوسائط متعددة.

## 6. تقسيم النص وRecursiveCharacterTextSplitter

ينفذ `recursive_chunk_text` في
[`src/bookqa/indexing/recursive_chunker.py`](../src/bookqa/indexing/recursive_chunker.py)
تقسيماً باستخدام LangChain `RecursiveCharacterTextSplitter`:

```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=chunk_size,
    chunk_overlap=overlap,
    separators=["\n\n", ". ", "? ", "! ", "\n", " ", ""],
    length_function=len,
    keep_separator="end",
)
```

القيم المستخدمة في `scripts/chunk_book.py` هي `chunk_size=1000` و
`overlap=150` حرفاً. يبدأ الـ splitter بالفواصل الأكبر مثل الفقرات، ثم ينتقل
إلى الجمل والأسطر والمسافات عند الحاجة. اختير لأنه يحافظ غالباً على حدود النص
المقروء بدلاً من تقسيم ثابت يتجاهل الفقرات.

يقسم `chunk_pages_recursive` كل صفحة على حدة؛ لذلك لا يعبر chunk حد الصفحة.
يسجل لكل chunk:

- `chunk_id`: مثل `page_0012_chunk_002`.
- `parent_id`: معرّف الصفحة الأب مثل `page_0012`.
- `page_number`: رقم الصفحة الأصلي.
- `text`: نص المقطع.

هذه علاقة أب/ابن بسيطة بين الصفحة ومقاطعها، وليست شجرة متعددة المستويات أو
ParentDocumentRetriever. في snapshot المحلي يوجد 1,514 chunk موزعة على 529 صفحة.

يوجد أيضاً `src/bookqa/indexing/chunker.py` لتقسيم word-based قديم بإعدادات
افتراضية 250 كلمة و40 كلمة overlap، لكنه ليس المسار الذي تستخدمه أوامر الكتاب
الحالية؛ المسار التنفيذي يستخدم `recursive_chunker.py`.

## 7. Embeddings

Embedding هو تمثيل رقمي للنص في فضاء متجهات. النصوص التي لها دلالة متقاربة قد
تكون متجهاتها أقرب وفق مقياس المسافة المستخدم. يحول
`HuggingFaceEmbeddings` نصوص chunks إلى vectors عند بناء الفهرس، ويحول السؤال
إلى vector عند البحث.

الإعداد الفعلي في `configs/embedding.yaml`:

| الخيار | القيمة |
|---|---|
| `model_name` | `BAAI/bge-small-en-v1.5` |
| `device` | `cuda` |
| `batch_size` | `32` |
| `normalize_embeddings` | `true` |
| `query_encode_kwargs.prompt_name` | `query` |

تستخدم `create_embedding_model` من
[`src/bookqa/indexing/embedder.py`](../src/bookqa/indexing/embedder.py)
`langchain_huggingface.HuggingFaceEmbeddings`. تمرر `encode_kwargs` لوثائق
المصدر و`query_encode_kwargs` للسؤال؛ إعداد `prompt_name: query` يميز إدخال
السؤال حسب إعداد نموذج BGE. في Chroma الحالي أبعاد المتجه 384، وهو ما يطابق
`BAAI/bge-small-en-v1.5`.

إذا لم يتوفر CUDA في Streamlit، فإن
`load_app_resources` يغير إعداد الجهاز لهذه الجلسة إلى CPU ويعرض ذلك في حالة
Embedding. هذا لا يغير ملف `configs/embedding.yaml`. كما يستخدم مسار UI
`local_files_only=True`؛ لذلك لا يحاول تنزيل embedding model عند تشغيل التطبيق
أو إعادة تحميل الخدمات.

`create_embedding_model` يمرر إعداداً منفصلاً لترميز الاستعلام:

```python
HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs={"device": device},
    encode_kwargs={"batch_size": batch_size, "normalize_embeddings": normalize_embeddings},
    query_encode_kwargs={
        "batch_size": batch_size,
        "normalize_embeddings": normalize_embeddings,
        **(query_encode_kwargs or {}),
    },
)
```

## 8. ChromaDB والتخزين الدائم

تنشئ `create_vector_store` في
[`src/bookqa/indexing/vector_store.py`](../src/bookqa/indexing/vector_store.py)
واجهة LangChain `Chroma` باستخدام:

- اسم collection: `bookqa_bge_small_recursive_v1`.
- مجلد persistence: `data/vector_store`.
- metadata للمجموعة: `hnsw:space=cosine`.

تخزن `index_chunks` النصوص في Chroma مع `chunk_id`, `parent_id`, و
`page_number` كـ metadata. يعتمد البحث على النصوص المخزنة، ويستعيد metadata
لكي تظهر مراجع الصفحات في التطبيق.

إنشاء LangChain `Chroma` يحدد persistence ومقياس المسافة صراحة:

```python
Chroma(
    collection_name=collection_name,
    embedding_function=embedding_model,
    persist_directory=str(persist_directory),
    collection_metadata={"hnsw:space": "cosine"},
)
```

وفقاً للمجموعة المحلية التي تم فحصها، يوجد 1,514 vector document وmetadata الفعلية
تحدد cosine metric. واجهة Streamlit تتحقق من وجود ملف Chroma والـ collection
وأنها غير فارغة؛ لا تنشئ أو تعيد بناء الفهرس تلقائياً.

## 9. Semantic Search وCosine Distance

`search_chunks` في [`src/bookqa/retrieval/search.py`](../src/bookqa/retrieval/search.py)
يستخدم LangChain `similarity_search_with_score`. القيمة المعادة من Chroma هي
raw distance، وليست احتمالاً أو نسبة ثقة. في collection الحالي:

- المقياس هو cosine distance.
- المسافة الأقل تعني تشابهاً أعلى.
- يحسب `HybridRetriever` قيمة `semantic_relevance = 1.0 - distance`.

تستخدم `BookQAPipeline` `min_semantic_relevance=0.55` لمقارنة هذه القيمة، وليس
مسافة Chroma أو RRF أو BM25. تعريف collection metadata في `vector_store.py`
وتحقق collection المحلية هما الأساس لهذا التحويل.

البحث يعيد المسافة الخام من Chroma:

```python
results = vector_store.similarity_search_with_score(
    query=query.strip(),
    k=k,
)
```

## 10. BM25

BM25 ترتيب lexical محلي داخل `HybridRetriever`؛ لا يحتاج خدمة بحث إضافية.
يحصل على النصوص والـ metadata من chunk JSON، ويحسب لكل chunk تكرار الكلمات
باستخدام `Counter`.

المكونات الرياضية المستخدمة:

- \(N\): عدد الوثائق/المقاطع.
- \(df(t)\): عدد المقاطع التي تحتوي المصطلح \(t\).
- \(tf(t,d)\): مرات ظهور المصطلح في المقطع \(d\).
- \(dl\): طول المقطع بعد tokenization.
- \(avgdl\): متوسط أطوال المقاطع.
- `k1=1.2` و`b=0.75` ثابتان داخل معادلة التنفيذ.

معادلة IDF:

\[
IDF(t) = \ln\left(1 + \frac{N - df(t) + 0.5}{df(t) + 0.5}\right)
\]

ومساهمة المصطلح في درجة المقطع:

\[
IDF(t)\frac{tf(t,d)(k_1+1)}
{tf(t,d)+k_1(1-b+b\frac{dl}{avgdl})}
\]

في التنفيذ، `k1 + 1 = 2.2`. طول الوثيقة هو مجموع تكرارات الكلمات
`sum(token_frequencies.values())`، وليس عدد الكلمات الفريدة. تستخدم tokenization
حروفاً صغيرة و`[a-z0-9]+`، مع استبعاد مجموعة stopwords ثابتة. Query terms هي
مجموعة من الكلمات بعد إزالة stopwords.

يحسب التنفيذ طول الوثيقة من تكرارات الكلمات:

```python
self._document_lengths = [sum(tokens.values()) for tokens in self._term_frequencies]
```

درجة BM25 لا تقارن مباشرة بحد cosine؛ لذلك يحسب النظام أيضاً
`bm25_query_coverage = matched_unique_query_terms / unique_content_query_terms`.
الحد الحالي `0.75`. هذه heuristic لتقليل lexical matches الضعيفة وليست درجة
احتمالية للصلة.

## 11. Reciprocal Rank Fusion (RRF)

يستقبل النظام ترتيب semantic وBM25 ويجمع مساهمة كل نتيجة حسب ترتيبها:

\[
RRF(d) = \sum_{r \in \{semantic,bm25\}} \frac{1}{k + rank_r(d)}
\]

يستخدم التنفيذ `rrf_k=60` افتراضياً. كل retriever يرشح حتى 8 نتائج من إعدادات
`configs/rag.yaml`. إذا ظهر chunk في الاثنين، تجمع مساهمتا ترتيبه؛ وإذا ظهر في
واحد فقط، يحتفظ بمساهمته. القيمة الأعلى تجعل النتيجة أعلى في القائمة.

تضاف مساهمة الرتبة لكل chunk عند دمج القائمتين:

```python
fusion[chunk_id] = fusion.get(chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)
```

## 12. HybridRetriever وعقد الدرجات

`HybridRetriever` في
[`src/bookqa/retrieval/hybrid.py`](../src/bookqa/retrieval/hybrid.py)
يجمع semantic search وBM25. النتيجة هي `RetrievalResult`، وفيها درجات منفصلة:

| الحقل | المعنى |
|---|---|
| `semantic_distance` | raw Chroma cosine distance أو `None` إذا لم يوجد semantic match |
| `semantic_relevance` | `1 - semantic_distance` أو `None` |
| `bm25_score` | raw lexical score أو `None` |
| `bm25_query_coverage` | نسبة query content terms المطابقة أو `None` |
| `rrf_score` | score المستخدم لترتيب دمج القائمتين |
| `matched_by` | `semantic` و/أو `bm25` |
| `document` | LangChain `Document` مع النص والـ metadata |

فصل هذه القيم يمنع مقارنة BM25 أو RRF بحد cosine. تحفظ النتائج `page_number`
و`chunk_id` من المستندات. ترتيب القائمة النهائية يحدده `rrf_score`، بينما
`BookQAPipeline` يطبق شروط القبول على `semantic_relevance` أو
`bm25_query_coverage`.

## 13. Context Construction

`build_context` في [`src/bookqa/rag/context.py`](../src/bookqa/rag/context.py)
يستقبل `RetrievalResult` بعد filtering. لكل مقطع، يضيف header يحدد الصفحة
ومعرّف chunk:

```text
[Source: page 341, chunk page_0341_chunk_003]
...
```

يمنع تكرار `chunk_id`، ويبني النص حتى حد `max_context_characters=8000`. إذا لم
يتبق إلا أقل من 300 حرف لمقطع جديد، يتوقف؛ وإذا كان هناك مساحة كافية ولكنه لا
يتسع للمقطع كاملاً، يقتطع المقطع. يعيد الدالة كذلك قائمة `page_number` و
`chunk_id` التي تم إدخالها ضمن السياق. هذه القائمة هي مصادر السياق، وليست
نتيجة تحقق factual.

## 14. Grounding Prompt

`GROUNDING_PROMPT` في [`src/bookqa/rag/prompts.py`](../src/bookqa/rag/prompts.py)
هو `ChatPromptTemplate` من LangChain. يوجه النموذج إلى:

- الإجابة من السياق فقط.
- ذكر رقم الصفحة للادعاءات الواقعية.
- التصريح بعدم كفاية النص بدلاً من التخمين.
- إرجاع الإجابة النهائية دون reasoning خاص.
- إضافة قسم `Sources`.

هذا توجيه للنموذج وليس validator. قد لا يلتزم النموذج بكل التعليمات، لذلك تعرض
الواجهة نتيجة page-number matching ولا تدعي أن النص تحقق منه منطقياً.

## 15. Ollama والـ Language Model

`create_chat_model` في [`src/bookqa/rag/llm.py`](../src/bookqa/rag/llm.py)
ينشئ LangChain `ChatOllama` افتراضياً. القيم الفعلية من
`configs/rag.yaml`:

| الخيار | القيمة |
|---|---|
| `provider` | `ollama` |
| `model` | `qwen3.5:2b` |
| `temperature` | `0.0` |
| `base_url` | `null`؛ يستخدم `ChatOllama` العنوان الافتراضي المحلي |

يمرر factory `reasoning=False` لـ `ChatOllama`. توجد كذلك إمكانية اختيار OpenAI
في factory والـ CLI، وتتطلب extra `openai` ومتغير البيئة `OPENAI_API_KEY`.
واجهة Streamlit ترفض أي provider غير Ollama لتبقى محلية ولا تستدعي API مدفوعاً.

لا يقوم `langchain-ollama` بتنزيل النموذج تلقائياً كجزء من هذا الكود؛ يجب أن
يكون model متاحاً في Ollama. يقوم UI بقراءة `/api/tags` للتحقق من الخدمة واسم
النموذج، ويعرض رسالة واضحة إذا تعذر الاتصال أو كان النموذج غير مثبت.

ينشئ factory نموذج المحادثة المحلي بإعدادات قابلة للتمرير:

```python
ChatOllama(model=model, temperature=temperature, reasoning=False)
```

## 16. دور LangChain

المشروع يستخدم وحدات LangChain محددة بدلاً من بناء كل ربط يدوياً:

- `langchain-text-splitters`: `RecursiveCharacterTextSplitter`.
- `langchain-huggingface`: `HuggingFaceEmbeddings`.
- `langchain-chroma`: `Chroma`.
- `langchain-core`: `Document`, `ChatPromptTemplate`, و`BaseChatModel`.
- `langchain-ollama`: `ChatOllama`.

يحتفظ كود BookQA بالمنطق الخاص بالمشروع، مثل BM25 وRRF وسياسة relevance،
بينما توفر LangChain واجهات موحدة للمكونات والتكاملات.

## 17. BookQAPipeline خطوة بخطوة

`BookQAPipeline` في
[`src/bookqa/rag/pipeline.py`](../src/bookqa/rag/pipeline.py) ينفذ الترتيب التالي:

1. يرفض سؤالاً فارغاً.
2. يستدعي `Retriever.retrieve(question)` الذي يمر عبر `HybridRetriever`.
3. يسجل تفاصيل النتائج في `retrieved_chunks`.
4. يقبل نتيجة إذا كان `semantic_relevance >= 0.55` أو
   `bm25_query_coverage >= 0.75`.
5. يشترط وجود نتيجتين مؤهلتين على الأقل (`minimum_retrieval_results=2`).
6. عند عدم كفاية النتائج، يعيد رسالة امتناع دون استدعاء LLM.
7. يمرر النتائج إلى `build_context` بحد 8,000 حرف.
8. يملأ `GROUNDING_PROMPT` بالسؤال والسياق وينادي `chat_model.invoke`.
9. يزيل reasoning/thinking blocks عند ورود content على شكل blocks، ويرفع
   `RuntimeError` إذا لم يوجد نص نهائي.
10. يعيد `AnswerResult` الذي يحتوي `answer`, `sources`, و`retrieved_chunks`.

مقتطف filtering من التنفيذ:

```python
relevant = [
    result
    for result in results
    if (
        result.bm25_query_coverage is not None
        and result.bm25_query_coverage >= self.min_bm25_query_coverage
    )
    or (
        result.semantic_relevance is not None
        and result.semantic_relevance >= self.min_semantic_relevance
    )
]
```

## 18. Streamlit والتواصل مع Backend

`app.py` هو entry point. يستخدم `st.cache_resource` لتخزين pipeline والـ models
وموارد البحث بين عمليات rerun، و`st.cache_data` لتخزين صورة الصفحة بعد رسمها.
تحفظ المحادثة في `st.session_state.messages`.

تُخزن موارد التطبيق على مستوى عملية Streamlit:

```python
@st.cache_resource(show_spinner="Connecting to the local BookQA services...")
def get_app_resources(project_root: str) -> AppResources:
    return load_app_resources(Path(project_root))
```

`src/bookqa/ui/service.py` يفصل إعداد البيانات وتجهيز النتيجة عن عرض المكونات:

- `load_app_resources` يقرأ YAML ويعيد حالة مستقلة `ready`, `unavailable`, أو
  `not_checked` لكل من Ollama، والنموذج المحدد، وEmbedding، وChroma، وRAG
  pipeline، وPDF. يفحص model tags عبر Ollama API، ويهيئ embedding من الملفات
  المحلية فقط. يفتح collection الموجودة ولا يعيد بناء index.
- `answer_question` يستدعي الـ pipeline ويحول `AnswerResult` إلى `AnswerDisplay`.
- `prepare_answer` يفصل صفحات كل النتائج المسترجعة عن صفحات السياق التي مررت
  فعلياً إلى النموذج.
- `audit_page_citations` يقرأ أنماطاً مثل `page 341`, `pp. 341`, و`pages 341-342`,
  ثم يقارن الأرقام بصفحات السياق. المطابقة لا تثبت support أو entailment.
- `clear_conversation_state` يمسح الرسائل واختيارات صفحات كل رسالة، ولا يمسح
  موارد النماذج أو الفهرس.

تعرض الواجهة `semantic_relevance`, `bm25_score`, `rrf_score`, الصفحة، ومعرّف
chunk في retrieval details. يمكن للمستخدم اختيار صفحة مصدر لعرض صورتها من PDF
باستخدام `render_page`. يوجد أيضاً Clear chat، أسئلة نموذجية، وحالة Ollama/PDF/
index. Clear chat يحفظ الموارد المحلية؛ أما Reload local services فيمسح cache
الـ pipeline ليعيد فحص الخدمات ويهيئها من جديد مع الاحتفاظ بسجل المحادثة والفهرس.
تظهر الإجابة بزمن توليدها وبقائمة مختصرة لصفحات PDF الفعلية ذات citations الفريدة.
تظل مطابقة أرقام الصفحات تحققاً مرجعياً فقط وليست تحققاً من factual support.

## 19. ملفات الإعداد ومتغيرات البيئة

| الملف | الاستخدام |
|---|---|
| `configs/embedding.yaml` | اسم embedding model، الجهاز، batch size، normalization، query prompt |
| `configs/index.yaml` | Chroma collection وpaths لـ vector storage وchunk JSON |
| `configs/rag.yaml` | provider/model، temperature، top-k، context limit، relevance thresholds |
| `configs/default.yaml` | فارغ في checkout الحالي ولا يقرأه مسار التطبيق |

لا يوجد `.env` loader أو إعداد مركزي مستخدم من `src/bookqa/config.py`؛ الملف
الأخير فارغ. يعتمد app على YAML. متغير `OPENAI_API_KEY` يستخدم فقط عند اختيار
OpenAI عبر backend/CLI، وليس بواسطة Streamlit الافتراضي. يستخدم Ollama عنوانه
المحلي الافتراضي عندما تكون `base_url: null`.

يوجد في metadata الخاص بالمشروع في `pyproject.toml` وصف قديم يذكر OCR؛ هذا الوصف
لا يعكس التنفيذ الحالي، إذ لا يوجد OCR في مسار التطبيق.

يستبعد `.gitignore` مجلد `data/` وملفات PDF و`.env` ومخرجات النماذج. لذلك يجب
توفير الكتاب والـ generated index محلياً بدلاً من توقع وجودها في Git.

## 20. الاختبارات وRuff

اختبارات `pytest` الحالية تستخدم ملفات PDF اصطناعية وfake retrievers/chat models
بدلاً من إجراء API calls. تغطي:

- `test_pdf_renderer.py`: شكل RGB، DPI، وinvalid inputs.
- `test_recursive_chunker.py`: حدود طول chunk والـ page metadata.
- `test_hybrid_retrieval.py`: semantic-only وBM25-only ودمج النتائج وحساب document
  length وstopwords.
- `test_rag_pipeline.py`: relevance filtering، حد النتائج، الامتناع، sources،
  ومنع عرض reasoning blocks.
- `test_llm.py`: اختيار Ollama/OpenAI وأخطاء provider/dependency باستخدام mocks.
- `test_ui_service.py`: استخراج page references ومقارنتها بصفحات السياق وفصل
  retrieved pages عن context pages.

لا توجد في مجموعة الاختبارات الحالية benchmark آلي لجودة إجابات LLM أو factual
entailment. يطبق Ruff قواعد `E`, `F`, `I`, `UP`, `B` مع `line-length=100` و
target `py312` كما في `pyproject.toml`.

## 21. مسار التنفيذ الكامل

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit / CLI
    participant Pipeline as BookQAPipeline
    participant Hybrid as HybridRetriever
    participant Chroma
    participant BM25
    participant Context as build_context
    participant Ollama as ChatOllama

    User->>UI: Enter question
    UI->>Pipeline: answer(question)
    Pipeline->>Hybrid: retrieve(question)
    Hybrid->>Chroma: similarity_search_with_score
    Chroma-->>Hybrid: Documents + cosine distances
    Hybrid->>BM25: score loaded chunks
    BM25-->>Hybrid: BM25-ranked chunk IDs
    Hybrid-->>Pipeline: RetrievalResult list ranked by RRF
    Pipeline->>Pipeline: Filter by semantic relevance or query coverage
    Pipeline->>Context: Build bounded, source-labelled context
    Context-->>Pipeline: Context + source page/chunk metadata
    Pipeline->>Ollama: Grounding prompt + question + context
    Ollama-->>Pipeline: Final answer
    Pipeline-->>UI: AnswerResult
    UI->>UI: Match cited page numbers to context pages (Streamlit only)
    UI-->>User: Answer, page references, scores, optional page image
```

## 22. القيود الحالية والتطوير المستقبلي

### غير مطبق حالياً

- OCR للصفحات التي لا تحتوي على نص قابل للاستخراج.
- استخراج الصور المضمنة أو duplicate detection.
- OpenCV preprocessing.
- Table/diagram understanding أو multimodal embedding.
- YOLO-based layout detection.
- Agentic workflows.
- Langfuse tracing/observability.
- Retrieval benchmark أو answer quality evaluation.
- Factual citation verifier؛ المتاح page-number matching فقط.

### تحسينات مستقبلية مقترحة

يمكن إضافة OCR عند وجود حاجة فعلية بعد قياس native extraction، ثم إضافة image/table
extraction وربطها بصفحات المصدر. يمكن تقييم multimodal RAG أو YOLO لتقسيم layout
بعد وجود مجموعة بيانات مناسبة. وينبغي إضافة benchmark يقيس retrieval recall و
citation support قبل اعتماد threshold بدلاً من اعتبار score heuristic ضماناً.
يمكن استخدام Langfuse للملاحظة التشغيلية، وAgentic capabilities فقط إذا احتاجت
حالات الاستخدام فعلاً إلى تخطيط أو أدوات متعددة.

## 23. الخلاصة

يجمع BookQA مكونات قابلة للفهم والصيانة لبناء مسار RAG محلي: النص المستخرج
وmetadata يحافظان على مرجع الصفحة؛ Embeddings وChroma يقدمان semantic retrieval؛
BM25 يحسن مطابقة المصطلحات؛ وRRF يدمج الترتيبين قبل بناء سياق محدود وإرساله إلى
Ollama. يوفر Streamlit طبقة استخدام تعرض النتائج ومصادر الصفحات دون إعادة تنفيذ
منطق الاسترجاع أو الادعاء بأن citation matching تحقق factual.

تصلح هذه البنية كنموذج أكاديمي للوصول إلى المعرفة داخل كتاب تقني، مع إبقاء
المحتوى والنموذج محليين. لكن التوسع إلى صور وجداول أو استخدام أعلى المخاطر
يتطلب أولاً multimodal ingestion وتقييماً للـ retrieval والتحقق من دعم الادعاءات
بالمصادر.
