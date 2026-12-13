# LangChain for Rust

LangChain'in Rust ile, performans ve güvenlik odaklı olarak yeniden yazımı. Klasör düzeni
Python deposunu izler.

```text
libs/
├── core/             langchain-core: ortak arayüzler, ağ erişimi yok
│   └── src/
│       ├── messages/          mesajlar, streaming parçaları
│       ├── prompts/           metin ve sohbet şablonları
│       ├── language_models/   ChatModel arayüzü, yapılandırılmış çıktı
│       ├── runnables/         pipe, join, batch, retry, timeout, fallback
│       ├── output_parsers/    metin, JSON, liste
│       ├── tools/             araç tanımı ve korumalı çalıştırma
│       ├── embeddings/  documents/  vectorstores/  retrievers/
│       ├── testing/           sahte model ve embedding
│       └── utils/             gizli anahtar, retry, JSON Schema
├── text-splitters/   langchain-text-splitters
├── soup/             langchain-soup: Beautiful Soup 4.15 + Python 3.14 html.parser'ın birebir karşılığı
├── document-loaders/ langchain-document-loaders: metin, Markdown, CSV, JSON, HTML, PDF, dizin
├── http/             langchain-http: sağlayıcıların ortak HTTP katmanı
├── checkpoint/         langgraph-checkpoint: kayıt ve uzun süreli hafıza (anlamsal arama, TTL)
├── checkpoint-sqlite/  langgraph-checkpoint-sqlite: kalıcı kayıt ve kalıcı Store
├── checkpoint-postgres/ langgraph-checkpoint-postgres: Postgres kaydı ve Store (pgvector varsa onu kullanır)
├── checkpoint-mongodb/ langgraph-checkpoint-mongodb: MongoDB kaydı ve Store
├── checkpoint-redis/   langgraph-checkpoint-redis: Redis kaydı (tam ve sığ), Store ve düğüm önbelleği
├── langgraph/          langgraph: durumlu graf motoru
│   └── src/
│       ├── graph/             StateGraph, kenarlar, doğrulama, Mermaid çizimi
│       ├── pregel/            adımların çalıştırılması, devam etme, geçmişe dönme
│       ├── runtime/           Context, Command, interrupt, streaming
│       └── prebuilt/          hazır mesaj durumu
├── langchain/          langchain: agent ve tek noktadan erişim
│   └── src/agents/
│       └── middleware/        özetleme, PII, araç ve model limiti, retry, yedek model, korumalar,
│                              yapılacaklar, LLM ile araç seçimi, araç emülatörü
├── mcp-adapters/       langchain-mcp-adapters: MCP araçları, prompt'ları, kaynakları (stdio, HTTP, SSE,
│                       websocket); LangChain araçlarını MCP sunucusu yapma (`server` özelliği)
├── deepagents/         deepagents: uzun ve açık uçlu işler için agent
│   └── src/
│       ├── backends/          dosyalar: konuşma içinde, diskte, Store'da, karışık
│       ├── middleware/        dosya araçları, alt agent, arka plan alt agent, skill, hafıza, taşıma
│       ├── js.rs              alt agent başlatan betikler için Boa sandbox'ı (isteğe bağlı)
│       ├── permissions.rs     dosya izinleri
│       └── execute.rs         komut çalıştırma (isteğe bağlı)
├── community/        langchain-community: her entegrasyon ayrı özellik (Fireworks, Together,
│                     Perplexity, DeepInfra, Moonshot, Novita, Baseten, llama.cpp, Hugging Face,
│                     IBM watsonx, Writer, Replicate, Voyage, Jina; vektör depoları pgvector,
│                     Chroma, Milvus, Elasticsearch, OpenSearch, Supabase, Upstash,
│                     Azure AI Search, Astra DB, Cassandra (scylla sürücüsü), ClickHouse,
│                     turbopuffer; sohbet geçmişleri dosya, Postgres, Upstash Redis, DynamoDB,
│                     Firestore; Upstash Redis depo ve önbellek; arXiv, Tavily, Vespa retriever'ları)
└── partners/         sağlayıcılar, her biri ayrı crate
    ├── openai/       sohbet, embedding, Azure OpenAI, moderasyon
    ├── anthropic/    sohbet
    ├── ollama/       sohbet, embedding
    ├── google-genai/ Gemini: sohbet, embedding
    ├── google-vertexai/ Vertex AI: sohbet, embedding (servis hesabı, ADC, metadata sunucusu)
    ├── mistralai/    Mistral: sohbet, embedding
    ├── cohere/       sohbet, embedding, rerank
    ├── groq/  xai/  deepseek/  openrouter/   OpenAI uyumlu sohbet
    ├── pinecone/     Pinecone vektör veritabanı
    ├── qdrant/       Qdrant vektör veritabanı (REST)
    ├── redis/        Redis vektör deposu (RediSearch), sohbet geçmişi, ByteStore, model önbelleği
    ├── weaviate/     Weaviate vektör veritabanı (REST + GraphQL)
    ├── mongodb/      MongoDB Atlas Vector Search (resmi sürücü, rustls)
    ├── neo4j/        Neo4jGraph, Neo4jVector, sohbet geçmişi, GraphCypherQAChain (HTTP Query API)
    ├── cloudflare/   Workers AI sohbet, embedding, rerank; Vectorize, D1, AI Search
    ├── apify/  exa/  Apify aktörleri ve dataset'leri; Exa arama
    ├── daytona/  runloop/  e2b/   deepagents için sandbox sağlayıcıları
    ├── vercel/  databricks/       Vercel Sandbox ve Databricks sandbox'ları (REST)
    ├── agentcore/    Bedrock AgentCore Code Interpreter (SigV4 + AWS event stream)
    ├── modal/        Modal sandbox'ları (gRPC kontrol düzlemi + komut yönlendiricisi, tonic)
    └── openshell/    NVIDIA OpenShell sandbox'ları (gRPC, tonic)
```

## Hangisi ne zaman?

| Kütüphane | Ne için |
| --- | --- |
| `langchain` | Araç kullanan bir agent'ı hızlıca kurmak |
| `langgraph` | Adımları kendiniz belirlemek: dallanma, paralellik, onay, kaldığı yerden devam |
| `deepagents` | Dosyalarla çalışan, işi alt agent'lara bölen, uzun süren agent'lar |

`deepagents`, `langchain` agent'ını kurar; o da bir `langgraph` grafıdır.

```rust
// langchain (LangChain v1 `createAgent`; `Agent::builder` de çalışır)
let agent = create_agent(model).system("Kısa yanıt ver.").tool(search).build()?;
let outcome = agent.run("Merhaba").await?;

// langgraph
let graph = StateGraph::<MyState>::new()
    .add_node("draft", draft)
    .add_node("review", review)
    .add_edge(START, "draft")
    .add_edge("draft", "review")
    .compile_with(CompileOptions { checkpointer: Some(saver), ..Default::default() })?;

// deepagents
let agent = create_deep_agent(model)
    .backend(Arc::new(FilesystemBackend::new("./proje")?))
    .subagent(SubAgent::new("reviewer", "Kodu inceler.", "Hataları bul."))
    .build()?;
```

Agent'ın tipli ek durumu (`stateSchema`): alanlar `AgentState.data` içinde üst düzey
anahtarlardır. Middleware kendi şemasını `Middleware::state_schema` ile bildirir; ayrılmış
adlar ve farklı şemalı aynı alan `build()` sırasında hata verir.

```rust
#[derive(Default, Serialize, Deserialize, JsonSchema)]
struct Oturum { kullanici: String, ziyaret: u32 }

let agent = create_agent_from("openai:gpt-5")?           // veya create_agent(model)
    .state_schema::<Oturum>()
    .middleware(FileSearch::new("./proje")?)              // glob_search, grep_search
    .middleware(Shell::new().working_dir("./proje"))      // kalıcı `shell`, onay ister
    .approve_by_interrupt()
    .checkpointer(saver)
    .build()?;
let sonuc = agent.invoke_with_state(mesajlar, &Oturum::default(), &thread).await?;
let oturum: Oturum = sonuc.extra()?;
// Middleware/araçlarda: state.extra::<Oturum>()?, Hook::default().set_state(&oturum)?,
// AgentUpdate::default().set("ziyaret", 2)?
```

Sağlayıcılar `langchain` özellikleriyle açılır: `openai`, `anthropic`, `ollama`,
`google-genai`, `mistralai`, `pinecone`, `qdrant`, `redis`, `weaviate`, `mongodb`, `mcp`.

Sohbet geçmişi: `core::chat_history` (`ChatMessageHistory`, `InMemoryChatMessageHistory`,
`WithMessageHistory`); community özellikleri `file-history`, `postgres-history`,
`upstash-redis`, `dynamodb` (AWS SigV4, `langchain-http`'in `aws-sigv4` özelliği), `firestore`;
retriever özellikleri `arxiv`, `tavily`, `vespa`. Agent'lar için checkpointer tercih edilir.

Düğüm seçenekleri ve graf çizimi:

```rust
let graph = StateGraph::<MyState>::new()
    .add_node_with("fetch", NodeOptions::new().retry(RetryPolicy::default()).cache(CachePolicy::default()), fetch)
    .add_node_with("sum", NodeOptions::new().defer(), sum) // diğer dallar bitince çalışır
    .add_node("recover", recover)
    .on_error("fetch", "recover") // denemeler bitince hata buraya gider
    .compile()?;
println!("{}", graph.get_graph(false).draw_mermaid()?);
```

Dinamik alt agent'lar (`deepagents` crate'inde `dynamic-subagents` özelliği): model, alt
agent'ları döngüyle ve paralel başlatan JavaScript yazar; betik Boa motorunda çalışır.

```rust
let agent = create_deep_agent(model)
    .subagent(SubAgent::new("researcher", "Bir konuyu araştırır.", ""))
    .dynamic_subagents() // `eval` aracını ekler
    .build()?;
// Modelin yazabileceği betik:
// const konular = ["a", "b", "c"];
// const sonuçlar = await Promise.all(konular.map((k) => task("researcher", k)));
// return sonuçlar.join(", ");
```

Betikte dosya, ağ, `Date` ve `Math.random` yoktur; tek dış bağlantı `task`'tır. Betik boyutu,
`task` sayısı (64), döngü, özyineleme ve süre (10 dk) sınırlıdır. Boa belleği sınırlayamaz ve
`map` gibi yerleşik fonksiyonların içindeki kod dışarıdan durdurulamaz; süre dolunca araç hata
döner, ama betiğin thread'i döngü ve özyineleme sınırları onu durdurana kadar çalışabilir.
Güvenmediğiniz modellerle süreç düzeyinde bellek ve CPU sınırı kullanın.

Bir agent'ın `finish` alanına bakmadan yanıtını kullanmayın; yarıda kalmış olabilir.

Model seçme, geçmişi kısaltma ve doküman arama:

```rust
let model = init_chat_model("anthropic:claude-sonnet-5-5")?; // anahtar ortam değişkeninden
let kısa = Trim::last(4_000).apply(&mesajlar); // sistem mesajı kalır, araç çağrısı bölünmez
let ara = create_retriever_tool(
    Arc::new(VectorStoreRetriever::new(store).with_k(4)),
    "search_docs",
    "Proje dokümanlarında arar.",
)?;
```

Tek akışta her şey (Python'daki `astream_events` karşılığı): düğüm başlangıç/bitişleri,
araç çağrıları, model token'ları, güncellemeler ve durum.

```rust
let mut akış = agent.stream(Agent::input(mesajlar), &RunConfig::default(), &StreamMode::ALL);
while let Some(öğe) = akış.next().await {
    if let StreamItem::Event(olay) = öğe? {
        match olay.kind {
            EventKind::Message(parça) => print!("{}", parça.text()),
            EventKind::ToolStarted(çağrı) => println!("[araç] {}", çağrı.name),
            EventKind::ToolEnded(sonuç) => println!("[bitti] {}", sonuç.name),
            _ => {}
        }
    }
}
```

LangChain'in `streamEvents` biçiminde olaylar (`on_chat_model_stream`, `on_tool_start`,
`on_chain_end`…) ve aynı olayları alan callback'ler (`CallbackHandler`):

```rust
let mut olaylar = agent.stream_events_with(
    Agent::input(mesajlar),
    &RunConfig::default().with_callback(Arc::new(izleyici)),
    EventFilter::new().include_types(["chat_model", "tool"]),
);
while let Some(olay) = olaylar.next().await {
    let olay = olay?;
    if olay.event == "on_chat_model_stream" { /* olay.data.chunk */ }
}
```

Kendi grafını kuranlar için LangGraph'ın hazır parçaları: `ToolNode` ve `tools_condition`.

```rust
StateGraph::<MessagesState>::new()
    .add_node("agent", model_düğümü)
    .add_node("tools", ToolNode::new([ara])?.node())
    .add_edge(START, "agent")
    .add_conditional_edges("agent", tools_condition, ["tools", END])
    .add_edge("tools", "agent")
    .compile()?;
```

Hazır middleware'lere ek olarak `FileSearch` (bir klasörde `glob_search` / `grep_search`,
klasör dışına çıkamaz) ve `Shell` (kalıcı kabuk oturumu; her komut varsayılan olarak onay ister,
ortam değişkenleri aktarılmaz).

`AutoMode`, seçilen araçların her çağrısını çalışmadan önce ayrı bir hakem modele sorar; riskli
bulunan çağrı çalışmaz, model nedenini araç sonucu olarak görür. Hakem hata verirse çalıştırma
varsayılan olarak durur (`AutoModeFailure` ile engelle/izin ver seçilebilir).

```rust
let agent = create_agent(model.clone())
    .middleware(AutoMode::new(hakem, ["delete_file", "send_email"])?.with_threshold(0.5))
    .build()?;
```

Claude'un kendi araçları: `StateClaudeTextEditor` / `FilesystemClaudeTextEditor`
(`text_editor_20250728`), `StateClaudeMemory` / `FilesystemClaudeMemory` (`memory_20250818`,
`/memories` dışına çıkamaz), `ClaudeBash` (`bash_20250124`, `Shell` üzerine; onay ister) ve
`StateFileSearch`. Anthropic modellerine yerel araç türü olarak, diğer sağlayıcılara normal
JSON şemalı araç olarak gönderilir. Dosya sistemi sürümleri kök klasörün dışına (`..`, sembolik
bağlantı, sürücü harfi) çıkamaz ve boyut sınırlıdır.

Çoklu agent: bir agent'ı araç yapmak, yönetici (supervisor), sürü (swarm) ve yönlendirici
(router). Takımlar da birer `Agent`'tır; onay soruları ve kaldığı yerden devam ekip içinde de
çalışır.

```rust
let ekip = Supervisor::new(model, [("weather", "Hava durumunu bilir.", hava_agent)])
    .max_turns(20)
    .build()?;
let sürü = Swarm::new([("alice", alice), ("bob", bob)]).build()?; // `transfer_to_bob` ile devreder
let araç = agent_as_tool("research", "Bir konuyu araştırır.", araştırmacı)?;
// Soruyu sınıflandırır, uygun agent'ları paralel çalıştırır ve cevapları birleştirir.
let yönlendirici = Router::new(model)
    .agent("github", "Kod ve issue'lar.", github_agent)
    .agent("notion", "Şirket dokümanları.", notion_agent)
    .build()?;
```

`deepagents` içinde `RubricMiddleware`: cevap bir ölçüt listesine (rubric) göre ayrı bir modelle
puanlanır; geçmezse geri bildirimle tekrar denenir (varsayılan en fazla 3 kez).

```rust
let agent = create_deep_agent(model).rubric(RubricMiddleware::new(hakem)).build()?;
let sonuç = agent.invoke_with_state(mesajlar, &RubricInput::new("- Kaynak verildi\n- Türkçe"), &config).await?;
```

MCP sunucularının araçları (`mcp` özelliği):

```rust
let istemci = MultiServerMcpClient::new([
    ("files", Connection::Stdio(StdioConnection::new("npx", ["-y", "@modelcontextprotocol/server-filesystem", "."]))),
    ("docs", Connection::StreamableHttp(HttpConnection::new("https://ornek.com/mcp").bearer_token(token))),
])?;
let agent = Agent::builder(model).tools(istemci.tools().await?).build()?;
```

stdio sunucuları kabuk olmadan, temizlenmiş ortam değişkenleriyle başlar ve kapanınca alt
süreçleriyle birlikte sonlandırılır. HTTP yalnızca https ile (yerel adres hariç) ve
yönlendirmesiz çalışır. Araç sayısı, yanıt boyutu ve süreler sınırlıdır.

Korumalar (guardrails): `ContentFilter` kelime ve regex kurallarıyla, `SafetyGuard` ayrı bir
hakem modelle girdiyi ve çıktıyı denetler. Engellenen çıktının araç çağrıları çalışmaz;
hakem hata verirse içerik varsayılan olarak engellenir. Token'lar akarken geldiği için, sonradan
engellenen bir yanıtın parçaları istemciye ulaşmış olabilir.

## Örnekler

API anahtarları `OPENAI_API_KEY` ve `ANTHROPIC_API_KEY` ortam değişkenlerinden okunur.
Ollama anahtar istemez.

```sh
# İnternet ve anahtar gerektirmez
cargo run -p langchain --example rag_offline
cargo run -p langgraph --example approval
cargo run -p langgraph --example approval -- true

# Model gerektirir
cargo run -p langchain --example chat --all-features -- ollama <model>
cargo run -p langchain --example agent --all-features -- openai <model>
cargo run -p langchain --example agent --all-features -- anthropic
cargo run -p deepagents --example assistant -- anthropic claude-opus-5-5 ./proje "Testleri incele"

# Hız ölçümü
cargo run --release -p langchain --example speed
```

## Güvenlik

- `unsafe` kod tüm workspace'te yasaktır (bağımlılıklar hariç).
- API anahtarları loglarda görünmez, hata metinlerinden silinir; `SecretString` belleği
  bırakılırken temizlenir. HTTP kütüphanesinin tuttuğu kopya için bu geçerli değildir.
- TLS zorunludur; düz HTTP yalnızca bu bilgisayara izinlidir. Yönlendirmeler izlenmez.
- Her istekte zaman aşımı, her yanıtta boyut sınırı vardır. Yarıda kesilen yanıt hata verir.
- Şablonlarda yalnızca `{isim}` vardır; eklenen değerler yeniden yorumlanmaz.
- Araç argümanları tipe göre doğrulanır. Çökme, zaman aşımı ve iç hatalar modele sızmaz.
- `with_approval()` ile işaretlenen araçlar onaylayan yoksa çalışmaz. Onay sayısı bekleyen
  çağrı sayısıyla eşleşmezse hiçbiri çalışmaz.
- Cevaplanmış bir onay ikinci kez kullanılamaz; yutulan bir `interrupt` yine de durdurur.
- Dosya araçları verilen klasörün dışına çıkamaz; `..`, sürücü adları ve linkler reddedilir.
- Komut çalıştırma varsayılan olarak kapalıdır. `LocalShellBackend` (`UnsandboxedShell`) veya
  `Shell` middleware'i ile açılırsa komutlar, Python'daki gibi, varsayılan olarak **onaysız**
  çalışır. Onay için `LocalShellBackend::with_command_approval()`, `Shell::with_approval()`
  veya `approve_tools(["execute"])` kullanın. Komutlara ortam değişkenlerinden yalnızca
  açıkça verilenler aktarılır (Windows'ta PowerShell için `SystemRoot` verin). Host modunda sandbox yoktur:
  çalışan komut, kullanıcının yapabildiği her şeyi yapabilir; dosya izinleri ve klasör
  sınırı komutlara uygulanmaz. Yalıtım için `DockerExecutionPolicy` kullanın.
- Agent'ın tur, token ve paralellik sınırları vardır. Yarım kalan yanıttaki araçlar çalışmaz.

Sizin sağlamanız gerekenler:

- `thread_id` bilen o konuşmayı okur. Kimliğin o kullanıcıya ait olduğunu siz kontrol edin.
- Kayıtlar şifrelenmez; SQLite dosyasını konuşmaların kendisi gibi koruyun.
- Aynı konuşmayı aynı anda iki süreçte çalıştırmayın; kilit yalnızca tek süreç içindedir.
- Bir düğüm hata veya onaydan sonra baştan çalışabilir. `interrupt` öncesindeki yan etkiler
  tekrara dayanıklı olmalıdır.
- PII middleware'i yalnızca biçiminden tanınan verileri bulur ve ilk girdi kaydını silmez.

Kütüphane prompt injection'ı önleyemez: dışarıdan gelen metin modeli yönlendirebilir.
Yan etkisi olan araçlara onay koyun ve yetkilerini dar tutun.

## Geliştirme

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
cargo audit
```

## Python sürümünden farklar

- Durum ve güncellemeler Rust tipidir. Reducer yerine `State::apply` yazılır.
- Koşullu kenarlar gidebilecekleri düğümleri baştan bildirir.
- Agent'ın sistem mesajı konuşmayla birlikte kaydedilmez.
- `grep` düz metin arar, `write_file` var olan dosyanın üzerine yazmaz.

## İzleme

Graf çalışmaları, düğümler, model ve araç çağrıları `tracing` span'ları üretir
(`langgraph.run`, `langgraph.node`, `langchain.model`, `langchain.tool`). Mesaj içeriği
yazılmaz; yalnızca adlar, kimlikler ve token sayıları. Görmek için uygulamanızda bir
`tracing-subscriber` kurun.

## Faz 1 ile eklenenler

- **langgraph:** Functional API (`func::Entrypoint`, `func::Task`), kayıt modları
  (`Durability::{Sync, Async, Exit}`), `StreamMode::Debug`, araç ilerleme olayları, `Change<T>`
  (Overwrite karşılığı) ve `Untracked<T>`. Ayrı girdi/çıktı şemaları gerekmez: girdi zaten
  `State::Update` tipidir, çıktı `RunOutput.state`'ten seçilir.
- **langchain:** `ToolStrategy` / `ProviderStrategy` ile yapılandırılmış çıktı, HITL'de `respond`
  kararı ve `InterruptMode::PerCall`, `ToolRuntime::progress`; middleware'ler: `ModelRefusal`,
  `ToolError`, `DynamicSystemPrompt`, `ModelRouter`, `ProviderToolSearch`, `AnthropicPromptCaching`,
  `AnthropicPauseTurn`, `OpenAiModeration`, `PiiRedaction`.
- **core:** `filter_messages`, `count_tokens_approximately`, `InMemoryRateLimiter`,
  `InMemoryCache` / `Cached`, `LocalFileStore`, `EncoderBackedStore`.
- **deepagents:** `SandboxBackend`, `BaseSandbox`, `LocalShellBackend` (sandbox değildir),
  harness profilleri, `PatchToolCalls`, `UnsupportedContent`, `on_complete`, async alt agent'larda
  `update` / `cancel` / `list`, `/blobs` taşıma, ses ve video okuma, Anthropic için otomatik
  prompt caching. `executor()` kaldırıldı: `execute` aracı için backend olarak bir sandbox verin.

## Faz 2 ile eklenen sağlayıcılar

`init_chat_model("sağlayıcı:model")` şu adları tanır: `openai`, `azure_openai`, `anthropic`,
`ollama`, `google_genai`, `google_vertexai`, `mistralai`, `cohere`, `groq`, `xai`, `deepseek`,
`openrouter`, `fireworks`, `together`, `perplexity`, `deepinfra`, `moonshot`, `novita`, `baseten`,
`llamacpp`, `huggingface`, `ibm`, `writer`, `replicate`. Her biri kendi özelliğiyle derlenir
(community olanlar `community` özelliğiyle). Rerank için `DocumentCompressor` / `Reranker` ve
`ContextualCompressionRetriever` eklendi (Cohere, Voyage, Jina).

Bu sağlayıcılar sahte sunucuyla (wiremock) test edildi, gerçek servislerle denenmedi.

## Faz 3 ile eklenenler

- **Arama:** MMR, `EnsembleRetriever`, BM25, `MultiQueryRetriever`, `ParentDocumentRetriever`,
  yerel HNSW indeksi, indeksleme (`index`, `RecordManager`; bellek ve SQLite).
- **Vektör veritabanları:** pgvector, Qdrant, Chroma, Redis, Milvus, Elasticsearch, OpenSearch,
  Weaviate, MongoDB Atlas, Supabase, Upstash, Azure AI Search, Astra DB, Cassandra, ClickHouse,
  Turbopuffer.
- **Konuşma geçmişi:** `ChatMessageHistory`, `WithMessageHistory`; bellek, dosya, Postgres, Redis,
  Upstash, DynamoDB (kendi SigV4 imzamızla), Firestore.
- **Depolar ve önbellekler:** Redis ve Upstash anahtar-değer depoları ve model önbellekleri.
- **Retriever'lar:** arXiv, Tavily, Vespa.

Hepsi sahte sunucuyla ya da sunucu gerektirmeyen testlerle doğrulandı; gerçek servislerle
denenmedi. Sunucu gerektiren testler `LANGCHAIN_TEST_*_URL` değişkenleri verilince çalışır.

## Faz 4 ile eklenenler

- **Ortak arayüz:** `langchain_core::BaseLoader` (async `load` / `lazy_load`);
  `langchain_document_loaders::AsyncLoader` dosya yükleyicilerini bu arayüze uyarlar.
- **Dosya biçimleri** (`langchain-document-loaders`): DOCX, PPTX, EPUB, SRT/WebVTT, Notion dışa
  aktarımı, Obsidian kasası. Zip bombası, XML derinliği ve arşivden dışarı yol kaçışına karşı
  sınırlar `Limits` içindedir.
- **Web ve bulut** (`langchain-community`): `WebBaseLoader`, sitemap, site tarama
  (`RecursiveUrlLoader`), GitHub, S3 (MinIO/R2 dahil), Google Cloud Storage, Azure Blob (SAS veya
  bearer token). Sayfa çeken `WebFetcher` iç ağ ve bulut metadata adreslerini reddeder, kontrol
  ettiği IP'ye bağlanır ve her yönlendirmeyi yeniden denetler.
- **SaaS ve ses:** YouTube altyazısı (resmî olmayan uç nokta), Confluence, Jira Cloud, Notion API,
  Airtable, Firecrawl, AssemblyAI, OpenAI Whisper.
- **Araçlar** (`langchain_community::tools`): Tavily, DuckDuckGo, Brave, SerpAPI, Serper, SearxNG,
  Wikipedia, Wolfram Alpha, hesap makinesi, Stack Exchange, Gmail, Google Calendar, Discord,
  AWS Lambda, Step Functions. Yan etkisi olan araçlar (gönderme, oluşturma, çalıştırma) varsayılan
  olarak onay ister ve hata alınca tekrar denenmez.

Bunlar da yalnızca sahte sunucuyla test edildi.

## Python eşitliği turu

- **Store** (`langgraph.store` referansına göre): `$eq/$ne/$gt/$gte/$lt/$lte` filtreleri, `TtlConfig`
  (`omit_expired`, `refresh_on_read`) ve `TtlSweeper`, `list_namespaces` (`MatchCondition`,
  `max_depth`), `batch` ve `GetOp`/`PutOp`/`SearchOp`/`ListNamespacesOp`, alan yolları (`a.b`,
  `arr[*].x`), `AsyncBatchedStore`. Postgres'te `AnnIndexConfig` (HNSW, IVFFlat, `halfvec`) ve
  `DistanceType`. Postgres testleri `libs/checkpoint-postgres/docker-compose.yml` ile gerçek
  pgvector'e karşı çalışır (`LANGGRAPH_TEST_POSTGRES_URL`).
- **Shell:** `HostExecutionPolicy`, `DockerExecutionPolicy` (ağ kapalı, isteğe bağlı salt okunur kök,
  CPU/bellek sınırı), `CodexSandboxExecutionPolicy`; `RedactionRule`, açılış/kapanış komutları,
  `powershell()`. Docker testleri `LANGCHAIN_TEST_DOCKER=1` ile gerçek konteynerde çalışır.
  `ClaudeBash` aynı politikaları kullanır.
- **Araçlar:** her araç `ToolRuntime` (durum, context, store, yazıcı) görebilir ve `ToolCommand` ile
  durum güncellemesi, `goto` ve artifact döndürebilir; `return_direct`, `content_and_artifact`.
- **Agent:** `interrupt_before` / `interrupt_after`, `name` (cevaplara yazılır), `context_schema`;
  mesajlarda `name`, `ToolMessage.artifact`. `Pii` çıktıları Python'la aynıdır (`[REDACTED_EMAIL]`,
  SHA-256 hash). Router geçmişli kullanım (`with_history`), Rubric'te grader middleware/durum
  seçenekleri.

## Python eşitliği turu 2

- **Checkpoint:** Python'un v4 checkpoint düzeni, `CheckpointMetadata` (`source`, `step`, `parents`,
  `run_id`), görev bazında bekleyen yazmalar (`put_writes`), `get_state_history` ve metadata
  filtreleri; tamamlanmış görevler devamda yeniden çalışmaz. Bellek, SQLite, Postgres, MongoDB ve
  Redis kayıtları Python'un tablo/anahtar düzenini kullanır; eski kayıtlar okunur. Önbellek ve
  kayıtlar msgpack (`JsonPlusSerializer`) kullanır; `CachePolicy::with_key_func`.
- **Agent grafı:** her middleware kancası ayrı düğümdür (`PIIMiddleware[email].before_model`),
  adım limiti 10.007 ve hata metni Python'unkiyle aynıdır. Dönüştürücüler yalnızca
  `stream_events_v3`'te çalışır (Python'daki `version="v3"`).
- **Mesajlar:** içerik blokları Python v1 standardındadır (`url`, `base64`, `file_id`); araç
  mesajları resim ve dosya taşır. OpenAI `file` / `input_audio`, Anthropic `document`, Google
  `fileData` / `inlineData` Python entegrasyonları gibi gönderilir. Araçlarda `tags`, `metadata`,
  `extras`, `response_format`.
- **MCP:** artifact ve içerik blokları, interceptor'lar, log/ilerleme/elicitation/sampling/roots
  callback'leri, her çağrıda yeni oturum, SSE ve websocket (`websocket` özelliği), `to_fastmcp`.
- **Faz 5:** few-shot prompt'lar ve örnek seçiciler, `RunnablePassthrough`/`RunnableBranch`/
  `RunnableWithFallbacks`/`RunnableRetry` vb., Python'daki çıktı ayrıştırıcıları ve
  `OutputFixingParser`/`RetryOutputParser`, düz metin LLM (`OpenAi`, `OllamaLlm`), tiktoken ile
  bölme ve tüm dil ayırıcıları, Markdown/HTML/JSON bölücüleri, `SemanticChunker`,
  `SelfQueryRetriever` (vektör depoları için çeviriciler), `MultiVectorRetriever`,
  `TimeWeightedVectorStoreRetriever`, `MergerRetriever`, sıkıştırıcılar, `LLMListwiseRerank`.
- **Entegrasyonlar:** Neo4j, Cloudflare, Apify, Exa, Figma, GitBook, Google Scholar/Trends/Lens/
  Jobs/Finance/Places/Search, SearchApi; Daytona, Runloop, E2B,
  Vercel, Databricks, Modal, Bedrock AgentCore ve NVIDIA OpenShell sandbox'ları.

Gerçek sunucuya karşı test edilenler (Docker): Postgres (pgvector), MongoDB, Redis, Neo4j ve
Shell'in Docker modu. Model sağlayıcıları ve bulut servisleri sahte sunucuyla test edilir.

## Python eşitliği turu 3: varsayılanlar ve mesaj modeli

- **Varsayılanlar Python'la aynı:** agent'ta tur sınırı, araçlarda zaman aşımı/çıktı kesme yok;
  kesilen ya da reddedilen yanıttaki araç çağrıları çalışır; shell ve deep agent `execute` onaysız
  çalışır; `approve_tools` tek başına interrupt ile onay bekler. LangGraph durability `async`,
  eşzamanlılık sınırsız, önbellek yalnız `cache` verilince açık, `LANGGRAPH_DEFAULT_RECURSION_LIMIT`
  okunur.
- **Retry:** LangGraph `RetryPolicy` (0.5 sn, ×2, 128 sn, 3 deneme, jitter, `retry_on`,
  `default_retry_on`); `ModelRetry`/`ToolRetry` Python parametreleriyle (`on_failure`, `retry_on`,
  `backoff_factor`, `jitter`).
- **Middleware:** özetleme tetikleyicileri (token/mesaj/oran) ve Python prompt'u; LLMToolSelector
  `on_parsing_failure`; ToolCallLimit `exit_behavior`; ContextEditing `ClearToolUsesEdit`.
- **Deep Agents:** boş taban prompt, Python `MEMORY_SYSTEM_PROMPT`, thread başına bir kez yüklenen
  memory, Python gibi özetleme (`/conversation_history`), Python biçiminde `execute` çıktısı.
- **Mesajlar:** her mesajda `id`, `RemoveMessage`, `REMOVE_ALL_MESSAGES`, `add_messages`;
  `response_metadata` ve `additional_kwargs`; reasoning, alıntı ve sunucu aracı blokları (Anthropic
  thinking/citations, OpenAI annotations, Gemini/Ollama thinking); blok listeli system mesajı;
  ayrıntılı token kullanımı; `UsageMetadataCallbackHandler`.
- Python'la kalan farkların tam listesi: [docs/python-parity-gaps.md](docs/python-parity-gaps.md).

## Python eşitliği turu 4: model API'si, middleware ve inceleme

- **Model API'si:** `init_chat_model` / `ConfigurableModel`, `init_embeddings`,
  `with_structured_output` (method, include_raw, strict), model profilleri (`profile()`,
  `max_input_tokens`), tipli model hataları ve `lc_error_code`, fake chat modelleri,
  `batch_as_completed`, Python `RunnableRetry` gibi `with_retry`, `lc_run--<run_id>` mesaj id'leri.
- **Middleware:** dekoratör middleware'ler ve `can_jump_to`; Python wire biçiminde HITL; agent'ın
  `Runnable` olarak kullanımı ve `with_config`; Python araç sırası; özetleme ve ContextEditing Python
  parametreleri ve token sayacıyla.
- **LangGraph:** `ExecutionInfo`, `Interrupt.response_schema`, `interrupt_validated`, Python resume
  kuralları (hata veren düğümün aldığı cevap saklanır), önbellek işareti, `clear_cache` hatası.
- **İnceleme:** her alanın kodu Python kaynağıyla satır satır karşılaştırılıp ~80 fark düzeltildi;
  ayrıntılar [docs/python-parity-gaps.md](docs/python-parity-gaps.md) "Durum" bölümünde.

## Python eşitliği turu 5: agent durumu

- **Kanal başına durum:** `create_agent` durumu Python gibi her anahtar için ayrı bir kanaldır.
  `messages` `add_messages` ile birleşir, `jump_to` geçicidir, `run_model_call_count` gibi anahtarlar
  `UntrackedValue` olur (sürüm alır, değeri kaydedilmez). Reducer'lı kanallar şemadaki tipin boş
  değeriyle (`0`, `{}`, `[]`, `""`) başlar. Bildirilmemiş anahtarlara yazılanlar Python gibi atılır;
  middleware'ler yazdıkları anahtarları `state_schema` ile bildirmelidir.
- **Güncellemeler:** düz anahtarlar son yazılan değerle değiştirilir, okunan durumla birleştirilmez.
  `structured_response` cevabın kendisidir. `tools` düğümüne Python'un `Send("tools", [tool_call])`
  biçimi gider. Bir aracın `goto END` komutu Python gibi koşuyu bitirmez.
- **DeltaChannel:** quickjs anlık görüntüsü, deepagents `files` ve derin agent `messages` kanalları.
- **Eski checkpoint'ler:** bu sürümden önce Rust agent'larının kaydettiği checkpoint'ler (`data`,
  `run`, `thread`, `finish` alanlı tek kanal) okunamaz. 1.0 öncesi bir biçim değişikliğidir; eski
  thread'ler yeniden başlatılmalıdır.

## Python eşitliği turu 6: LangGraph, kalıcılık ve Deep Agents

- **LangGraph:** Python kanal modeli, düşük seviye Pregel API'si, alt graf düğümleri, giriş/çıkış
  şemaları, zaman aşımı politikaları, `get_graph()` çizimi, v3 akış projeksiyonları. Sürüm
  numaraları ve `versions_seen` Python'la aynı yazılır.
- **Kalıcılık:** checkpoint'ler Python biçimindedir (msgpack ext tipleri, xxh3 interrupt id'leri,
  `@task` PUSH write'ları); `EncryptedSerializer`, thread kopyalama/silme/budama; katı resume.
- **Deep Agents:** QuickJS kod yorumlayıcısı (Python'un wasm'ı, aynı anlık görüntü biçimi), video,
  `compact_conversation`, profiller ve skills; Modal, Vercel, AgentCore, Databricks, OpenShell.
- **`dcode` CLI** (`libs/deepagents-cli`) ve **ACP sunucusu** (`libs/deepagents-acp`): Python'daki
  Deep Agents Code'un Rust karşılığı — headless ve tam ekran arayüz, hook'lar, onay modları,
  maliyet takibi (genai-prices verisi), `/mcp`, `/plugins`, `/auth`, `/offload`, prompt önbelleği
  uyarıları.

## Python eşitliği turu 7: MCP ve sağlayıcılar

- **MCP:** `langchain-mcp-adapters` (FastMCP istemcisi, oturumlar, OAuth 2.1 ile dinamik istemci
  kaydı) ve `langchain.mcp.MCPAdapter`; elicitation interrupt olarak çalışır.
- **OpenAI:** Responses API, `stream_chunk_timeout`, SDK'nın zaman aşımı ve yeniden deneme
  varsayılanları. OpenAI uyumlu sağlayıcılar araç argümanlarını kendi Python paketleri gibi yazar.
- **Anthropic, Gemini/Vertex, Ollama, Mistral:** Python sınıflarının varsayılanları, istek alanları,
  hata metinleri ve yeniden deneme kuralları; `ChatAnthropicVertex`.
- **`langchain-aws`** (yeni): `ChatBedrockConverse`, `ChatBedrock`, `BedrockLLM`,
  `BedrockEmbeddings`; `init_chat_model("bedrock_converse:…")`.
- **Vektör depoları:** hibrit arama, `PGVector` ve v2 `PGVectorStore`, AlloyDB, BigQuery, Vertex
  Feature Store, Cosmos DB NoSQL, FAISS.
- **Topluluk:** LiteLLM, Azure AI Foundry, NVIDIA, Databricks, Cerebras; yerel embedding'ler;
  Unstructured, Google Drive, Excel, e-posta yükleyicileri; tarayıcı yükleyicileri (Playwright,
  Chromium, Browserbase, Browserless, Selenium), `AsyncHtmlLoader`; belge dönüştürücüleri
  (`BeautifulSoupTransformer`, `LongContextReorder`); semantik önbellekler; SQL ve Requests
  toolkit'leri. Kalan farklar `docs/python-parity-gaps.md` içinde.

## Henüz yok

- **langchain:** LangSmith'e gönderim (izleme `tracing` ve `CallbackHandler` ile yapılır).
- **Metin bölme:** spaCy'de yalnız İngilizce CNN modelleri çalışır (transformer modelleri ve diğer
  diller yok). `KonlpyTextSplitter` (`konlpy` özelliği) kurulu Java ve KoNLPy ister; bu ortamda
  gerçek bir JVM ile henüz denenmedi.
- **Topluluk entegrasyonları:** `langchain_community`'nin yüzlerce entegrasyonunun (belge
  yükleyicileri, araçlar, vektör depoları, retriever'lar, sohbet geçmişleri) bir kısmı var; eksikler
  partiler hâlinde ekleniyor. `WebBaseLoader` LangChain JS'i izler, Python'unkini değil.
- Sunucu, Studio ve LangSmith gibi platform ürünleri kapsam dışıdır.
