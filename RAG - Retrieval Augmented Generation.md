# RAG (Retrieval-Augmented Generation) - LangChain ile Uygulama

## RAG Nedir?

**RAG (Retrieval-Augmented Generation)**, büyük dil modellerinin (LLM) bilgi tabanlarından ilgili belgeleri alarak daha doğru ve güncel yanıtlar üretmesini sağlayan bir tekniktir.

### Neden RAG?

| Problem | RAG Çözümü |
|---------|-----------|
| LLM'ler eğitim verisiyle sınırlı | Harici bilgi kaynaklarına erişim |
| Hallucination (uydurma) riski | Gerçek kaynaklara dayalı yanıtlar |
| Güncel bilgi eksikliği | Dinamik veri kaynaklarından besleme |
| Domain-specific bilgi yetersizliği | Özel dokümanlarla zenginleştirme |

---

## RAG Mimarisi

```
┌─────────────────────────────────────────────────────────────────┐
│                         RAG Pipeline                             │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐       │
│  │   INDEXING   │    │  RETRIEVAL   │    │  GENERATION  │       │
│  │              │    │              │    │              │       │
│  │ 1. Load      │    │ 4. Query     │    │ 6. Prompt    │       │
│  │ 2. Split     │───▶│ 5. Search    │───▶│ 7. LLM       │       │
│  │ 3. Embed     │    │    (Top-K)   │    │ 8. Output    │       │
│  └──────────────┘    └──────────────┘    └──────────────┘       │
│         │                   │                    │               │
│         ▼                   ▼                    ▼               │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐       │
│  │ Vector Store │    │  Retriever   │    │   Response   │       │
│  │   (Chroma)   │    │              │    │              │       │
│  └──────────────┘    └──────────────┘    └──────────────┘       │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Kod Açıklaması (Satır Satır)

### 1. Gerekli Kütüphanelerin İmport Edilmesi

```python
import bs4
from langchain import hub
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
```

| Import | Açıklama |
|--------|----------|
| `bs4` | BeautifulSoup - HTML parsing için. Web sayfalarından içerik çekerken gereksiz HTML elementlerini filtrelemek için kullanılır |
| `hub` | LangChain Hub - Hazır prompt template'leri çekmek için. Community tarafından oluşturulmuş prompt'lara erişim sağlar |
| `RecursiveCharacterTextSplitter` | Uzun dokümanları küçük parçalara (chunk) bölmek için. Embedding modelleri sınırlı token kabul ettiğinden gerekli |
| `WebBaseLoader` | Web sayfalarından doküman yüklemek için. URL'den içerik çeker |
| `Chroma` | Vektör veritabanı. Embedding'leri saklar ve benzerlik araması yapar |
| `StrOutputParser` | LLM çıktısını string'e dönüştürür |
| `RunnablePassthrough` | Chain içinde veriyi olduğu gibi geçirir |
| `ChatOpenAI, OpenAIEmbeddings` | OpenAI'ın chat modeli ve embedding modeli |

---

### 2. INDEXING - Doküman Yükleme

```python
loader = WebBaseLoader(
    web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
    bs_kwargs=dict(
        parse_only=bs4.SoupStrainer(
            class_=("post-content", "post-title", "post-header")
        )
    ),
)
docs = loader.load()
```

**Ne yapıyor?**
- `WebBaseLoader`: Belirtilen URL'den web sayfasını çeker
- `web_paths`: Yüklenecek URL'lerin tuple'ı (birden fazla URL olabilir)
- `bs_kwargs`: BeautifulSoup ayarları
- `SoupStrainer`: Sadece belirtilen CSS class'larına sahip elementleri parse et
  - `post-content`: Ana makale içeriği
  - `post-title`: Makale başlığı
  - `post-header`: Header bilgileri
- `loader.load()`: Dokümanları yükler, `Document` nesneleri listesi döner

**Neden önemli?**
Tüm HTML yerine sadece anlamlı içeriği çekerek:
- Gereksiz navigation, footer, ads gibi gürültüyü eleriz
- Daha temiz ve alakalı chunk'lar elde ederiz
- Token maliyetini düşürürüz

---

### 3. INDEXING - Doküman Bölme (Chunking)

```python
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(docs)
```

**Ne yapıyor?**
- `RecursiveCharacterTextSplitter`: Akıllı metin bölücü
- `chunk_size=1000`: Her parça maksimum 1000 karakter
- `chunk_overlap=200`: Parçalar arası 200 karakter örtüşme

**Neden Chunking?**
```
┌─────────────────────────────────────────────────────────────┐
│                    Orijinal Doküman                          │
│  [═══════════════════════════════════════════════════════]   │
│                         10,000 karakter                      │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    Chunk'lara Bölünmüş                       │
│  [════1════]                                                 │
│        [════2════]     ← 200 karakter overlap                │
│              [════3════]                                     │
│                    [════4════]                               │
│                          [════5════]                         │
│                                ...                           │
└─────────────────────────────────────────────────────────────┘
```

**Overlap neden var?**
- Cümle ortasından bölünmeyi önler
- Bağlam kaybını azaltır
- Bir fikrin iki chunk'ta da bulunmasını sağlar

**RecursiveCharacterTextSplitter nasıl çalışır?**
Şu sırayla bölmeye çalışır:
1. `\n\n` (paragraf)
2. `\n` (satır)
3. ` ` (boşluk)
4. `` (karakter)

---

### 4. INDEXING - Embedding ve Vector Store

```python
vectorstore = Chroma.from_documents(documents=splits,
                                    embedding=OpenAIEmbeddings())

retriever = vectorstore.as_retriever()
```

**Ne yapıyor?**

**Adım 1: Embedding**
```
"Task decomposition is..."  →  [0.023, -0.156, 0.891, ..., 0.445]
                                      1536 boyutlu vektör
```

Her chunk, `OpenAIEmbeddings` (text-embedding-ada-002) ile 1536 boyutlu bir vektöre dönüştürülür.

**Adım 2: Vector Store'a Kayıt**
```
┌─────────────────────────────────────────────────────────────┐
│                     Chroma Vector Store                      │
├──────────────────────────────────────────────────────────────┤
│  ID    │  Embedding Vector           │  Metadata + Content   │
├────────┼─────────────────────────────┼───────────────────────┤
│  001   │  [0.023, -0.156, ...]       │  "Task decomposition" │
│  002   │  [0.156, 0.234, ...]        │  "Agent memory..."    │
│  003   │  [-0.089, 0.567, ...]       │  "Planning is..."     │
│  ...   │  ...                        │  ...                  │
└────────┴─────────────────────────────┴───────────────────────┘
```

**Adım 3: Retriever Oluşturma**
```python
retriever = vectorstore.as_retriever()
```
- Varsayılan olarak "similarity" (benzerlik) araması yapar
- Top-K (varsayılan k=4) en benzer dokümanları döner

---

### 5. RETRIEVAL & GENERATION - Prompt

```python
prompt = hub.pull("rlm/rag-prompt")
```

**Ne yapıyor?**
LangChain Hub'dan hazır bir RAG prompt template'i çeker.

**`rlm/rag-prompt` içeriği:**
```
You are an assistant for question-answering tasks.
Use the following pieces of retrieved context to answer the question.
If you don't know the answer, just say that you don't know.
Use three sentences maximum and keep the answer concise.

Question: {question}
Context: {context}
Answer:
```

**Neden Hub kullanıyoruz?**
- Test edilmiş, optimize prompt'lar
- Versiyon kontrolü
- Community best-practice'leri

---

### 6. RETRIEVAL & GENERATION - LLM

```python
llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)
```

| Parametre | Değer | Açıklama |
|-----------|-------|----------|
| `model_name` | `gpt-3.5-turbo` | Kullanılacak model |
| `temperature` | `0` | Deterministic çıktı (yaratıcılık yok, tutarlı yanıtlar) |

**Temperature etkisi:**
- `0`: Her seferinde aynı yanıt (RAG için ideal)
- `0.7`: Dengeli yaratıcılık
- `1.0+`: Çok yaratıcı, rastgele

---

### 7. Post-Processing Fonksiyonu

```python
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)
```

**Ne yapıyor?**
Retriever'dan dönen doküman listesini tek bir string'e birleştirir.

```
Input:  [Document("Chunk 1..."), Document("Chunk 2..."), Document("Chunk 3...")]
                                    │
                                    ▼
Output: "Chunk 1...\n\nChunk 2...\n\nChunk 3..."
```

---

### 8. RAG Chain Oluşturma

```python
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
```

**LCEL (LangChain Expression Language) ile Pipeline:**

```
┌─────────────────────────────────────────────────────────────────┐
│                        RAG Chain Flow                            │
└─────────────────────────────────────────────────────────────────┘

   "What is Task Decomposition?"
              │
              ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 1: Parallel Execution                                      │
│  ┌─────────────────────────┐  ┌─────────────────────────────┐   │
│  │ retriever | format_docs │  │    RunnablePassthrough()    │   │
│  │                         │  │                             │   │
│  │  Query → Vector Search  │  │  Question'ı olduğu gibi     │   │
│  │  → Top-K Docs           │  │  geçir                      │   │
│  │  → Format as String     │  │                             │   │
│  └───────────┬─────────────┘  └──────────────┬──────────────┘   │
│              │                               │                   │
│              ▼                               ▼                   │
│         "context"                       "question"               │
└─────────────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 2: Prompt Template                                         │
│  ┌─────────────────────────────────────────────────────────────┐│
│  │ "You are an assistant... Context: {context} Question: ..."  ││
│  └─────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 3: LLM (gpt-3.5-turbo)                                     │
│  ┌─────────────────────────────────────────────────────────────┐│
│  │              Prompt → Model → Response                       ││
│  └─────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 4: StrOutputParser                                         │
│  ┌─────────────────────────────────────────────────────────────┐│
│  │         AIMessage → String (temiz metin)                     ││
│  └─────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────┘
              │
              ▼
   "Task decomposition is a technique..."
```

**Detaylı açıklama:**

| Bileşen | Açıklama |
|---------|----------|
| `{"context": ..., "question": ...}` | Dictionary, prompt'un input'larını tanımlar |
| `retriever \| format_docs` | Soru ile benzer chunk'ları bul ve string'e çevir |
| `RunnablePassthrough()` | Input'u (soruyu) değiştirmeden geçir |
| `\| prompt` | Context ve question'ı prompt template'e yerleştir |
| `\| llm` | Doldurulmuş prompt'u LLM'e gönder |
| `\| StrOutputParser()` | LLM yanıtını string olarak parse et |

---

### 9. Sorgu Çalıştırma

```python
rag_chain.invoke("What is Task Decomposition?")
```

**Tüm akış:**
```
1. Soru: "What is Task Decomposition?"
         │
2. Embedding: [0.123, -0.456, ...] (1536-dim)
         │
3. Vector Search: Cosine similarity ile en yakın 4 chunk
         │
4. Retrieved Chunks:
   - "Task decomposition can be done (1) by LLM..."
   - "Tree of Thoughts extends CoT..."
   - "Agent consists of planning, memory..."
   - "Self-reflection is crucial..."
         │
5. Prompt Oluşturma:
   "You are an assistant...
    Context: [retrieved chunks]
    Question: What is Task Decomposition?"
         │
6. LLM Generation
         │
7. Output: "Task decomposition is a technique that breaks
            down complex tasks into smaller, manageable
            subtasks. It can be achieved through..."
```

---

## Semantic Search vs Keyword Search

```
┌─────────────────────────────────────────────────────────────────┐
│                    Keyword Search (BM25)                         │
├─────────────────────────────────────────────────────────────────┤
│  Query: "car"                                                    │
│  Match: "car", "cars", "car's"                                  │
│  Miss:  "automobile", "vehicle", "Tesla"  ❌                    │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                    Semantic Search (Embeddings)                  │
├─────────────────────────────────────────────────────────────────┤
│  Query: "car" → [0.2, 0.5, ...]                                 │
│  Match: "automobile" → [0.21, 0.49, ...] (cosine sim: 0.95) ✓   │
│         "vehicle"    → [0.19, 0.52, ...] (cosine sim: 0.91) ✓   │
│         "bicycle"    → [-0.3, 0.1, ...] (cosine sim: 0.23) ❌   │
└─────────────────────────────────────────────────────────────────┘
```

---

## Chunking Stratejileri Karşılaştırması

| Strateji | Kullanım Alanı | Avantaj | Dezavantaj |
|----------|----------------|---------|------------|
| `CharacterTextSplitter` | Basit metinler | Hızlı | Semantic boundary yok |
| `RecursiveCharacterTextSplitter` | Genel kullanım | Akıllı bölme | - |
| `TokenTextSplitter` | Token-aware | Model limitlerine uygun | Yavaş |
| `MarkdownTextSplitter` | Markdown dosyaları | Header'lara göre bölme | Sadece MD |
| `HTMLHeaderTextSplitter` | HTML | Tag'lere göre bölme | Sadece HTML |

---

## Environment Kurulumu

### Paket Kurulumu
```bash
pip install langchain_community tiktoken langchain-openai langchainhub chromadb langchain
```

### LangSmith Ayarları (Opsiyonel - Debugging için)
```python
import os
os.environ['LANGCHAIN_TRACING_V2'] = 'true'
os.environ['LANGCHAIN_ENDPOINT'] = 'https://api.smith.langchain.com'
os.environ['LANGCHAIN_API_KEY'] = '<your-langsmith-api-key>'
```

LangSmith ile:
- Chain çalışmasını trace edebilirsiniz
- Her adımın input/output'unu görebilirsiniz
- Latency ve token kullanımını izleyebilirsiniz

### API Anahtarları
```python
os.environ['OPENAI_API_KEY'] = '<your-openai-api-key>'
```

---

## Best Practices

### 1. Chunk Size Optimizasyonu
```python
# Küçük chunk: Daha spesifik ama bağlam kaybı
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

# Büyük chunk: Daha fazla bağlam ama gürültü
text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=400)

# Optimal: Domain'e göre deneme yapın
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
```

### 2. Retriever Ayarları
```python
# Top-K sayısını ayarla
retriever = vectorstore.as_retriever(search_kwargs={"k": 6})

# MMR (Maximum Marginal Relevance) - Çeşitlilik için
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 6, "fetch_k": 20}
)
```

### 3. Metadata Kullanımı
```python
# Filtreleme için metadata ekle
docs = [
    Document(page_content="...", metadata={"source": "blog", "date": "2023-06"})
]

# Metadata ile filtrele
retriever = vectorstore.as_retriever(
    search_kwargs={"filter": {"source": "blog"}}
)
```

---

## Referanslar

- [LangChain RAG Tutorial](https://python.langchain.com/docs/tutorials/rag/)
- [LangSmith Documentation](https://docs.smith.langchain.com/)
- [Lilian Weng - LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/)
- [Chroma Documentation](https://docs.trychroma.com/)
