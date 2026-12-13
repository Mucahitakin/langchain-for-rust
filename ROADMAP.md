# Yol haritası: JavaScript LangChain ile tam eşitlik

Kaynak: docs.langchain.com (deepagents, langchain, langgraph) ve
reference.langchain.com (deepagents, langchain, langgraph, langchain-community), Aralık 2026.
Her fazdan önce ilgili sembollerin referans sayfaları ayrıca okunur.

## Faz 1: Çekirdek API eşitliği (tamamlandı, 5 Aralık 2026)

**langgraph**
- Functional API: `entrypoint`, `task`, `get_previous_state`, `entrypoint::final`
- Kayıt modları (`durability`: exit / async / sync)
- `UntrackedValue`, `Overwrite`, ayrı girdi/çıktı şemaları
- `debug` stream modu, araç ilerleme olayları (araç içinden akış), alt agent projeksiyonları (`streamEvents` v3)
- Postgres checkpointer ve Store

**langchain**
- Yapılandırılmış çıktı: `ToolStrategy` / `ProviderStrategy`
- HITL: `respond` kararı, `per_call` modu
- Middleware: model refusal, tool error, dynamic system prompt, model router, provider tool search,
  OpenAI moderation, Anthropic prompt caching, Anthropic pause turn, PII redaction kuralları
- `filter_messages`, `count_tokens_approximately`, hız sınırlayıcı, model önbelleği
- `LocalFileStore`, `EncoderBackedStore`

**deepagents**
- `LocalShellBackend`, `BaseSandbox` ve sandbox arayüzü
- Harness profilleri (`excludedTools`, `excludedMiddleware`, genel amaçlı alt agent ayarı)
- Patch tool calls ve unsupported content middleware'leri, otomatik prompt caching, completion callback
- Async alt agent'larda tam araç seti (`update` / `cancel` / `list`) ve bildirimler (aynı süreçte)
- `offloadBinaryContent`, video/ses okuma

## Faz 2: Sağlayıcılar (tamamlandı, 5 Aralık 2026)

- OpenAI uyumlu (ucuz): Azure OpenAI, Groq, OpenRouter, Fireworks, Together, DeepSeek, xAI, Perplexity,
  DeepInfra, Moonshot, Novita, Baseten
- Kendi API'si olanlar: Cohere, Voyage, Jina, Hugging Face,
  IBM watsonx, Vertex AI, Writer, Replicate
- Yerel: llama.cpp sunucusu

## Faz 3: Veri katmanı (tamamlandı, 5 Aralık 2026; LanceDB atlandı: Arrow gerektiriyor)

- Vektör veritabanları: pgvector, Qdrant, Chroma, Redis, Elasticsearch, OpenSearch, Milvus, Weaviate,
  MongoDB Atlas, Supabase, Upstash, Azure AI Search, Astra DB, Cassandra, ClickHouse, Turbopuffer,
  LanceDB; yerel HNSW
- Retriever'lar: BM25, MMR, Ensemble, MultiQuery, ParentDocument, arXiv, Tavily, Vespa
- Mesaj geçmişleri (Postgres, Redis, DynamoDB, Firestore, dosya), KV store'lar, önbellekler,
  indeksleme (RecordManager)

## Faz 4: Belge yükleyiciler ve araçlar (tamamlandı, 5 Aralık 2026)

Atlananlar: Azure Shared Key imzası (SAS ve bearer token var), robots.txt, Jira Data Center.
Tarayıcı gerektiren yükleyiciler (Playwright, Chromium, Browserbase, Browserless, Selenium) sonradan
eklendi (13 Aralık 2026).

- Yükleyiciler: DOCX, PPTX, EPUB, SRT, Notion/Obsidian dışa aktarımları, sitemap, özyinelemeli URL,
  GitHub, S3, GCS, Azure Blob, YouTube altyazısı, Confluence, Jira, Notion API, Airtable, Firecrawl,
  Whisper/AssemblyAI ses dökümü
- Araçlar: Tavily, DuckDuckGo, Brave, SerpAPI, Serper, SearxNG, Wikipedia, Wolfram Alpha, hesap makinesi,
  Stack Exchange, Gmail, Google Calendar, Discord, AWS Lambda / Step Functions

## Kapsam dışı

- Şimdilik: AWS Bedrock sağlayıcısı ve Bedrock prompt caching

- LangSmith ve ona bağlı her şey: izleme, Studio, Context Hub, Agent Server, `RemoteGraph`,
  uzak async alt agent'lar, LangSmith sandbox'ı
- Managed Deep Agents ve `mda` CLI
- Yalnızca tarayıcıda çalışanlar (WebLLM, Chrome AI, transformers.js)
- Kapanmış hizmetler (Rockset, Metal, Motorhead vb.)

## Performans

Her fazda: criterion ölçümleri (graf adımı, checkpoint yazma, JSON, akış), sıcak yolların profili.
