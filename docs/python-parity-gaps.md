# Python LangChain ile farklar — doküman denetimi (2026-12)

Kaynak: docs.langchain.com Python sayfaları (LangChain ~65, LangGraph 37, Deep Agents ~20 sayfa,
entegrasyon kategori indeksleri) ve reference.langchain.com. Her madde kodda doğrulandı, README'ye
güvenilmedi. Kapsam dışı: LangSmith, Agent Server/Studio, frontend (`useStream`), Managed Agents.

Etiketler: **YOK** = hiç yok, **KISMI** = var ama Python'dan farklı davranıyor.

## Durum

- **Faz A — tamamlandı.** A1–A17'nin hepsi Python kaynağına göre düzeltildi. Bilerek farklı kalan:
  Windows'ta shell ortamı Python gibi boştur (`SystemRoot` eklenmez; `cmd.exe` başlar, PowerShell
  8009001d hatasıyla başlamaz); varsayılan kabuk Python gibi `/bin/bash`'tir.
  Ek olarak ToolCallLimit `exit_behavior` ve
  ContextEditing `ClearToolUsesEdit` parametreleri (Faz D) yapıldı.
- **Faz B — tamamlandı (kalanlar aşağıda).** B1 (id'ler, `RemoveMessage`, `add_messages`), B2
  (`response_metadata`, `additional_kwargs`), B3 (reasoning, citation, refusal, server tool blokları,
  bloklarda `index`, bilinmeyen tipler `non_standard`), B4 (`ModelRequest.system_message`), B5 (token
  detayları; chunk usage Python `add_usage` gibi toplanır), B6 (kullanım callback'i, `lc_error_code`,
  tipli model hataları, `lc_run--<run_id>` mesaj id'leri). Kalanlar da kapandı:
  `add_messages(format="langchain-openai")`, `push_message`, sunucu aracı çağrılarının stream delta'ları.
- **Faz C — tamamlandı.** `init_chat_model` / `ConfigurableModel` (Python'un sıralı 30 sağlayıcı listesi,
  `model_kwargs` gövdeye açılır, kurucu alanları gövdeye gitmez), `init_embeddings`,
  `with_structured_output` (method, include_raw, strict, streaming), model profilleri
  (`ChatModel::profile()`), fake chat modelleri, `batch_as_completed`, `with_retry` (Python
  `RunnableRetry`: her hata, 3 deneme, tenacity beklemesi, Retry-After yok), `tool_choice` `"any"` ve
  `"required"` ayrı.
- **Faz D — tamamlandı.** Dekoratör middleware'ler, `can_jump_to`, HITL (Python wire biçimi, araç başına
  ve toplu mod), agent `Runnable`/`with_config`, `wrap_tool_call` olan middleware için araç düğümü,
  `jump_to` geçici değer, Python araç sırası (middleware araçları, kullanıcı araçları, structured),
  özetlemede bildirilen token tetikleyicisi ve ölçekli sayaç, Python `count_tokens_approximately`.
- **Faz E — tamamlandı.** Python kanal modeli (anahtar başına reducer, `LastValue` eşzamanlı yazma
  hatası, `Topic`, `EphemeralValue`, `AnyValue`, `UntrackedValue`, `DeltaChannel`), düşük seviye
  Pregel API'si, `input_schema`/`output_schema`, derlenmiş alt graf düğümleri, `Command` girdisi,
  zaman aşımı politikaları, `update_state` düğüm çıkarımı, `get_graph()` çizimi ve JSON şemaları.
  Sürüm numaraları Python gibi küresel en büyük sürümden ilerler; `versions_seen` yalnız tetikleyici
  kanalları kaydeder, Send ile çalışan düğüm hiçbir şey kaydetmez.
- **Faz F — tamamlandı.** v3 `stream_events` projeksiyonları, `checkpoints`/`tasks` modları, `messages`
  metadata'sı ve `nostream`, tuple ad alanları.
- **Faz G — tamamlandı.** `EncryptedSerializer`, `copy_thread`/`delete_for_runs`/`prune` bakım işleri,
  Python checkpoint biçimi: alt graf `checkpoint_ns`, fonksiyonel `@task` PUSH write olarak, xxh3
  interrupt ve görev id'leri, mesaj/`Send`/`Interrupt`/`Command` msgpack ext tipleri, katı resume
  (`RunConfig::with_strict_resume`).
- **Faz H — tamamlandı.** `dcode` CLI (`libs/deepagents-cli`: headless ve tam ekran arayüz, hook'lar,
  onay modları, maliyet takibi, thread sahiplik kilitleri, `/mcp`, `/plugins`, `/auth`, `/offload`,
  prompt önbelleği uyarıları, model yeniden deneme) ve ACP sunucusu (`libs/deepagents-acp`); builder,
  alt agent'lar, skills, profiller, `compact_conversation`; QuickJS kod yorumlayıcısı Python'un
  quickjs-rs wasm'ı ve QFGS anlık görüntü biçimiyle; video kare örnekleme; Modal, Vercel, AgentCore,
  Databricks, OpenShell sandbox'ları.
- **Faz I — tamamlandı.** `langchain-mcp-adapters` (FastMCP istemcisi, oturumlar, yapılandırma,
  dönüşümler, önbellek), OAuth 2.1 (dinamik istemci kaydı, PKCE, token yenileme), yeni
  `langchain.mcp.MCPAdapter` (hedefler, `ClientGroup`, `cache_mode`), elicitation'ın interrupt olarak
  çalışması.
- **Faz J — tamamlandı.**
  - OpenAI: Responses API, `include_response_headers`, `stream_chunk_timeout`
    (`StreamChunkTimeoutError` metni), SDK zaman aşımı/yeniden deneme varsayılanları (`timeout=None`,
    Retry-After sınırı).
  - Anthropic: beta özellikleri, `count_tokens`, `ChatAnthropicVertex` (Model Garden davranışı, GPT-2
    token sayımı `tiktoken` özelliği ile çekirdekte).
  - Gemini/Vertex: `GeminiSettings`, yerleşik araçlar, grounding, ses, logprobs, `candidate_count=1`,
    çağrı başına `generation_config`.
  - Ollama (`think`, seçenekler, stream ile `invoke`, Python literal argüman ayrıştırma) ve Mistral
    (Python varsayılanları, sha256/base62 araç id'leri, tipli içerik listeleri, tenacity yeniden deneme).
  - OpenAI uyumlu sağlayıcılarda araç argümanları her paketin `json.dumps` biçimiyle; NVIDIA ve
    Moonshot ham `tool_calls` geçişi.
  - Yeni `langchain-aws`: `ChatBedrockConverse`, `ChatBedrock` (InvokeModel, sağlayıcı başına prompt),
    `BedrockLLM`, `BedrockEmbeddings`, model profilleri, botocore hata metinleri ve legacy yeniden
    deneme; `init_chat_model("bedrock…")`.
  - Vektör depoları: trait eklemeleri, Qdrant/Pinecone/Weaviate/MongoDB hibrit arama, eski `PGVector`
    ve v2 `PGVectorStore`, AlloyDB (bağlayıcı, veritabanı içi embedding), BigQuery, Vertex Feature
    Store, Cosmos DB NoSQL, FAISS.
  - Topluluk: LiteLLM, Azure AI Foundry (Entra kimlikleri), NVIDIA, Databricks (OIDC, Azure CLI),
    Cerebras; yerel embedding (FastEmbed, sentence-transformers ONNX); Unstructured, Google Drive,
    Excel, e-posta, Outlook yükleyicileri; semantik önbellekler; MongoDB sohbet geçmişi; SQL ve
    Requests toolkit'leri; TavilyCrawl/Map; Elasticsearch/Wikipedia/MongoDB retriever'ları.
- **Bağımsız inceleme turu (2026-12) — tamamlandı.** Beş alanın (core, langchain, langgraph,
  deepagents, sağlayıcılar) diff'i Python kaynağıyla satır satır karşılaştırıldı; ~80 bulgu düzeltildi.
  Önemlileri: önbellek anahtarları sıralı JSON ile hesaplanır; `RunConfig::merge` etiketleri Python gibi
  birleştirir; düğüm hata verse de aldığı resume cevabı saklanır (yalnız doğrulamadan geçemeyen cevap
  atılır); cevaplanmamış görevler yeniden çalışıp tekrar sorar; önbellekten gelen güncelleme
  `__metadata__.cached` ile aynı chunk'ta gelir; erken bırakılan çalıştırma kuyruktaki yazmaları
  tamamlar; alt graf `checkpoint_ns` metadata'sı Python biçiminde; Anthropic/Gemini/Cloudflare/
  Perplexity akış usage'ı artış olarak gelir; deep agent silme/Ask kuralları, `_candidate_paths`,
  middleware sırası (HITL, UnsupportedContent, ModelRefusal, ExcludedTools) Python'la aynı.
- **Kalan farklar turu (2026-12) — tamamlandı.** Çekirdekte `messages::openai`
  (`convert_to_openai_messages`), Gemini'nin negatif usage artışı (`usage_decrease`), Python'daki gibi
  hata veren çok şemalı AutoStrategy, `get_num_tokens_from_messages` (OpenAI tiktoken, Gemini/Vertex
  `countTokens`, Bedrock), toplu `with_retry`'ın başarısızları birlikte yeniden çalıştırması, boş liste
  ile boş metin içeriğin ayrılması (human, system, tool), Azure `base_url`, watsonx CPD/AWS girişi ve
  `WATSONX_*` değişkenleri, ChatGPT aboneliği (Codex) girişi, Python REPL aracı, Apify, Cloudflare
  Browser Run, Azure paylaşılan token önbelleği (DPAPI/Keychain/libsecret) ve PKCS#12 anahtarları,
  Cosmos DB toplama sorguları ve V1 oturum token'ları, langdetect, tam `partition_html`/`partition_text`,
  pandas Excel biçimi, RTFDE, `NLTKTextSplitter`, `SpacyTextSplitter(pipeline="sentencizer")`, Docling
  (docling-serve üzerinden).
- **Bilerek / zorunlu olarak farklı kalanlar:**
  - `init_chat_model("huggingface:…")` uzak endpoint kullanır; Python `HuggingFacePipeline` her
    mimariyi PyTorch ile yerelde çalıştırır.
  - Bu sürümden önce Rust'ın kaydettiği checkpoint'ler okunamaz (1.0 öncesi biçim değişikliği).
  - CLI: Python kodu yükleyen eklenti/`class_path` özellikleri ve LangSmith bağlantıları yok; Unix'e özgü
    dosya izni, macOS Keychain ve Linux Secret Service kodu Windows'ta derlenip test edilmedi.
  - LiteLLM yalnız proxy istemcisi olarak var (kütüphane modu Python'un kendisidir).
  - Azure WAM broker (Windows'un yerel kimlik aracısı) ve Databricks `runtime` yöntemleri (Databricks
    çalışma ortamının içinde vardır) yok. DPAPI blob'larına açıklama yazılmaz (`unsafe` gerekir;
    Python'la birlikte çalışmayı etkilemez).
  - E-posta ekleri: txt, html, csv/tsv, xlsx/xls, md, xml, json, eml, msg, docx ve pptx Rust'ta;
    epub, org, rst, rtf, odt `pandoc` ile, doc ve ppt `soffice` ile bölümlenir. PDF, görsel ve ses
    ekleri uyarıyla atlanır (pdfminer yerleşim analizi, Tesseract, yerleşim modeli, Whisper yok).
    Kodlama tespiti `charset_normalizer` yerine `chardetng` kullanır: UTF-8 olmayan, kodlamasını
    bildirmeyen metinlerde sonuç farklı olabilir. Pandoc/soffice dönüşümleri ve docx/pptx/msg
    çıktıları Python'la yan yana çalıştırılmadı.
  - Unstructured'ın `UNSTRUCTURED_LANGUAGE_CHECKS` ayarı İngilizce kelime listesi ister. Python listeyi
    paketle getirir; burada bir bölümünün kaynağı belirsiz olduğu için gelmez. Dosya
    `UNSTRUCTURED_ENGLISH_WORDS_FILE` veya `set_english_words_file` ile verilir, yoksa hata döner.
  - spaCy: İngilizce CNN modelleri (`en_core_web_sm` ve benzerleri) `SpacyTextSplitter` ve
    Unstructured sınıflandırıcısında çalışır; beam search, floret vektörleri, transformer modelleri ve
    diğer diller hata verir. `f32` son basamakları Python'dan farklı olabilir. **Doğrulama:** yapay bir
    modelle numpy karşılığına göre, gerçek `en_core_web_sm` 3.8.0 ile de örnek cümlelerde denendi
    (etiketler, bağımlılıklar, cümle sınırları, kurulum); spaCy'nin kendisiyle yan yana çalıştırılmadı.
  - `KonlpyTextSplitter` (`konlpy` özelliği) kullanıcının kurulu KoNLPy'sini ve JVM'ini kullanır.
    **Doğrulama:** JVM'i başlatan bölüm hiç çalıştırılmadı (bu ortamda Java ve KoNLPy yok).
  - Docling yerel kütüphane yerine docling-serve HTTP API'si ile çalışır.
  - Tarayıcı yükleyicileri (`PlaywrightUrlLoader`, `AsyncChromiumLoader`, `BrowserbaseLoader`)
    Playwright sunucusu yerine Chromium'u doğrudan Chrome DevTools Protocol ile sürer. Seçiciler,
    görünürlük ve `storage_state` (çerez, `localStorage`, IndexedDB, OPFS) Playwright 1.65.2'nin
    sayfaya enjekte ettiği kendi betikleriyle çalışır (`browser/playwright/`, Apache-2.0). Seçiciler
    Playwright'ın sunucusu gibi iframe'lere girer (`content_frame`, `frame_locator()`), başka
    süreçte çalışan iframe'leri de kendi oturumlarıyla izler. Varsayılan tarayıcı Playwright'ın kurduğu en yeni Chromium'dur (Python kendi sürümüne bağlı
    revizyonu ister), yoksa kurulu Chrome/Edge.
    **Doğrulama:** aynı yerel sayfalar Python Playwright 1.65.2 (Chromium 159) ile yan yana açıldı;
    12 seçiciyle silme sonrası `page.content()`, `inner_text`, çerez/`localStorage`/IndexedDB,
    yanıt durumu ve başlıkları, seçici ve gezinme hata metinleri aynı
    (`tests/data/playwright_reference.json`). iframe'li sayfada 23 seçici ve 5 `inner_text`
    (aynı köken, başka köken, iç içe, gizli iframe; hatalar) aynı; `--site-per-process` ile başka
    süreçteki iframe'de de aynı (`tests/data/playwright_frames/`).
  - `SeleniumUrlLoader`, Selenium 4.55 gibi sürücüyü `SE_CHROMEDRIVER`/`SE_GECKODRIVER`,
    `executable_path`, sonra Selenium Manager ile bulur (sürücüyü gerekirse o indirir;
    `SE_MANAGER_PATH` ya da `PATH`'teki `selenium-manager`). Selenium Manager yoksa `PATH`'teki ya
    da önbellekteki sürücü kullanılır. Hatalar Selenium'un `check_response`'u gibi okunur (hata
    türüne göre eklenen belge bağlantısı, `Alert Text:`, Python'un kendi çöktüğü bozuk yanıtlar);
    öznitelikler Selenium'un `getAttribute` betiğiyle okunur (`selenium/getAttribute.js`,
    Apache-2.0). **Doğrulama:** chromedriver 158 + Chrome 158 ve geckodriver 0.37.1 + Firefox 162
    ile gerçek sayfa, metadata ve hata metinleri denendi; 33 sürücü yanıtında hata metni
    Selenium 4.55'in kendi koduyla aynı (`tests/data/selenium_check_response.json`).
  - `AsyncHtmlLoader` aiohttp yerine reqwest kullanır: başlık şablonunda `User-Agent` yoksa
    aiohttp kendi ajanını ekler, burada hiçbiri gönderilmez; bağlantı hatasının metni aiohttp'nin
    `Cannot connect to host …` kalıbındadır ama köşeli parantezdeki işletim sistemi mesajı
    reqwest'indir. `.xml` ile biten adreslerde Python lxml ile okur ve bozuk XML'i onarmaya
    çalışır; burada okuma ilk hatada durur. `lxml` ve `html5lib` ayrıştırıcıları yoktur (yalnız
    `html.parser`); Python'un `fake_useragent` ile rastgele ajan eklemesi yapılmaz.
    **Doğrulama:** meta veriler ve `BeautifulSoupTransformer` çıktısı, langchain_community'nin
    kendi kodunun Beautiful Soup 4.15 ile ürettiğiyle karşılaştırılır
    (`libs/community/tests/data/beautiful_soup_reference.json`).
  - Cloudflare Browser Run'ın Worker bağlaması (`env.BROWSER`) yalnız Worker içinde vardır; REST
    API kullanılır.
  - Yerel embedding'ler yalnız ONNX ile çalışır (torch yok).
  - JSON `NaN`/`Infinity` tutamadığından bu değerler bellekte `{"$python_float": "NaN"}` nesnesidir;
    Python biçimli okuyucu ve yazıcılar, `f64` alanları ve checkpoint'ler gerçek değeri korur.
    Nesneyi doğrudan inceleyen kullanıcı kodu sayı yerine bu nesneyi görür.
  - Önbellek `llm_string`'i artık her sağlayıcıda Python'un `_get_llm_string()` metnidir
    (`ChatModel::llm_string`). Python metninin buradaki ayarlardan bilinemediği yerlerde `None` döner
    ve eski sağlayıcı+model anahtarı kullanılır: bazı çıktı şemaları, Cohere araçları, açıklaması
    olmayan araçlar (OpenAI tabanlılar), LangSmith ağ geçidi, `AzureAiOpenAiApiChatModel`,
    `ChatMoonshot`, `ChatLlamaCpp`, `ChatNovitaAi`, `ChatCohere`'in fazladan ayarları, çekirdekteki sahte test modelleri. Bunlarda
    paylaşım için `with_llm_string` gerekir.
  - Pinecone `get_by_ids` Python'da olmayan bir ektir (langchain-pinecone'da hâlâ yok; başka
    hiçbir yol onu çağırmaz).
  - PGVector v2 metadata'sı asyncpg değerleridir; JSON'da karşılığı olmayanlar metindir (tarih ve
    saat `isoformat()`, `timedelta` `str()`, `bytes` base64, float'ın taşıyamadığı `Decimal`
    basamakları).
  - langdetect profil sırası Python'da `os.listdir`'e (dosya sistemine) bağlıdır; Rust sıralı
    listeyi (NTFS/APFS) kullanır, ext4'te Python'un son basamakları farklı olabilir.
  - Python'da istisna veren yollar (ChatBedrock'ta Anthropic dışı modelle stream, `RunnableRetry`
    toplu `pop(0)`) Rust'ta da aynı biçimde davranır.
- **Faz A/B sırasında bulunan farklar — çözüldü:** araç hataları Python gibi çalışmayı durdurur
  (yalnız şemaya uymayan argüman ve bilinmeyen araç mesaj olur; `ToolError`/`ToolRetry` yakalar;
  LangGraph `ToolNode` varsayılanı da aynı); yalnız geçersiz çağrı içeren yanıt çalışmayı bitirir ve
  geçersiz çağrılara bir sonraki model çağrısından önce Python'un hata mesajı eklenir;
  `StateSchema::private/omit_from_input/omit_from_output` ile özel state (agent düzeyinde: girdi ve
  çıktı/`values` akışı süzülür; LangGraph `StateGraph` düzeyinde `input_schema/output_schema` yok);
  `Middleware::wrap_model_call_extended` + `ExtendedModelResponse` ile state güncellemesi;
  `ModelRequest.system_message` (blok + `cache_control`); shell ortamı Python gibi boş.
  - Deep agent anahtarları özel işaretlendi, deep agent özetlemesi `ExtendedModelResponse` kullanıyor,
    model profilleri (`max_input_tokens`) eklendi — üçü de sonraki turlarda kapandı.

---

## Faz A — Davranışı Python'dan ayıran varsayılanlar (küçük iş, büyük etki)

| # | Fark | Python | Rust (dosya) |
|---|------|--------|--------------|
| A1 | Agent 10 model çağrısında duruyor | sınır 9 999 adım | `langchain/src/agents/builder.rs` `AgentLimits::default().max_turns = 10`, `nodes.rs::limit` |
| A2 | Araç zaman aşımı 60 sn, çıktı 100 KB'ta kesiliyor | sınır yok | `core/src/tools/registry.rs` `ToolLimits::default` |
| A3 | max_tokens/refusal durumunda araç çağrıları atlanıyor | çalıştırılır | `agents/outcome.rs` `Finish::Truncated/Refused` |
| A4 | `execute` (sandbox/yerel shell) varsayılan reddediliyor | serbest çalışır | `deepagents/src/backends/sandbox.rs` `commands_need_approval() = true` |
| A5 | Shell middleware onay istiyor, env devralmıyor | istemez, devralır | `agents/middleware/shell.rs` |
| A6 | `interrupt_on` tek başına çağrıları reddediyor | HITL'i açar | `approve_tools` + `approve_by_interrupt` gerekiyor |
| A7 | LangGraph durability varsayılanı `Sync` | `"async"` | `langgraph/src/runtime/durability.rs` |
| A8 | Retry: sıradan düğüm/araç hataları yeniden denenmiyor, 0.5s/30s | çoğu hata, 1s/60s, `retry_on`, `on_failure`, `backoff_factor`, `jitter` | `core/src/utils/retry.rs`, `middleware/retry.rs` |
| A9 | `max_concurrency` 64, aynı thread'de ikinci çalıştırma reddi | sınırsız, kilit yok | `graph/compiled.rs` |
| A10 | Düğüm önbelleği `cache` verilmeden de açık | yalnızca `compile(cache=)` ile | `graph/compiled.rs` `memory_cache` |
| A11 | Anthropic `temperature` reddediliyor | kabul edilir | `partners/anthropic/.../request.rs:243` |
| A12 | LLMToolSelector varsayılan fail-open | `on_parsing_failure='error'` | `middleware/tool_selection.rs` |
| A13 | ModelRetry tükenince hata fırlatıyor | `'continue'`: hata AI mesajı | `middleware/retry.rs` |
| A14 | Deep agent özetleme sabit 170k/6 mesaj, kayıtlı mesajları değiştiriyor | pencerenin %85'i, %10 tut, yalnız modele gideni değiştirir | `langchain/src/agents/middleware/summarization.rs` |
| A15 | Deep agent base prompt hep ekleniyor | BASE boş | `deepagents/src/agent.rs` |
| A16 | Memory yönlendirme prompt'u yok, her çağrıda okunuyor | `MEMORY_SYSTEM_PROMPT`, thread başına bir kez | `deepagents/src/middleware/memory.rs` |
| A17 | execute çıktısı `[exit code: N]` | `[Command succeeded with exit code 0]` | `backends/sandbox.rs` |

## Faz B — Mesaj modeli (birçok şeyin temeli)

- **B1 YOK** Human/System/Tool mesajlarında `id`; `RemoveMessage`, `REMOVE_ALL_MESSAGES`, id ile değiştiren `add_messages` reducer (`core/src/messages/mod.rs`, `prebuilt/messages.rs`, `agents/state.rs`).
- **B2 YOK** `response_metadata` / `additional_kwargs` (finish_reason, normalized_finish_reason, logprobs, model adı).
- **B3 KISMI** İçerik blokları: `reasoning`, `refusal`, `server_tool_call(_chunk)`, `server_tool_result`, text `annotations`/citations, `extras`, reasoning stream delta, `chunk_position` yok (`core/src/messages/content.rs`, `chunk.rs`).
- **B4 KISMI** `SystemMessage` içeriği yalnız `String` — blok listesi ve `cache_control` yok; `ModelRequest.system` `Vec<String>`.
- **B5 KISMI** `Usage`: reasoning, cache_creation, audio token detayları yok (`core/src/messages/ai.rs`).
- **B6 YOK** Notification metadata (`add_notification_metadata`), `pretty_print`, `lc_error_code`, tipli model hataları (`ModelRateLimitError`, `ContextOverflowError`, `ModelRefusalError.raw_message`).
- **B7 YOK** `UsageMetadataCallbackHandler` / `get_usage_metadata_callback`.
- Sağlayıcı yansıması: Anthropic citations düşüyor (`anthropic/.../response.rs:67`), OpenAI annotations ve logprobs düşüyor (`openai/.../response.rs`).

## Faz C — Model API'si

- **C1 KISMI** `init_chat_model(name)` — `model_provider`, `temperature`, `max_tokens`, `timeout`, `max_retries`, `api_key`, `base_url`, `rate_limiter`, `profile`, `configurable_fields`, `config_prefix` yok. `init_embeddings` yok.
- **C2 YOK** Model profilleri (`model.profile`: max_input_tokens, structured_output…) — özetleme kesirleri ve strateji seçimi buna bağlı.
- **C3 KISMI** `with_structured_output`: `method=`, `include_raw=`, `strict=`, JSON-dict şema yok; `ProviderStrategy(strict=)` yok.
- **C4 YOK** `batch_as_completed`, standart `parallel_tool_calls`, chat `logprobs`, `disable_streaming`, standart `reasoning_effort`, model düzeyinde varsayılan temperature (agent modeline).
- **C5 YOK** `bind_tools([{"type":"web_search"}])` sağlayıcı araç sözlükleri; `create_agent(tools=)` içinde de.
- **C6 KISMI** `FakeChatModel` cycling (`FakeListChatModel`) yok.

## Faz D — Agent / middleware

- **D1 YOK** Dekoratör/closure middleware (`before_model`, `after_model`, `wrap_model_call`, `wrap_tool_call` fonksiyon olarak).
- **D2 YOK** `can_jump_to` / `jump_to="tools"`; `ExtendedModelResponse` (wrap_model_call'dan state güncellemesi); `request.override(response_format=)`, `override(tool=)`.
- **D3 KISMI** HITL wire formatı: Rust `approve[]`/`edit.args`, Python `action_requests`/`review_configs`/`edited_action{name,args}`. `description_prefix`, `description`, `when`, `edit_notice` yok.
- **D4 KISMI** Middleware parametreleri: Summarization (`trigger` messages/fraction, `keep` tokens/fraction, `token_counter`, `summary_prompt`, `trim_tokens_to_summarize`); ToolCallLimit `exit_behavior` error/end; ContextEditing (`clear_at_least`, `clear_tool_inputs`, `exclude_tools`, `placeholder`); ToolRetry `tools=None` = hepsi; ModelFallback string model.
- **D5 KISMI** `Agent` bir `Runnable` değil (`batch`, `with_config`); `invoke(version="v2")` çıktı şekli farklı.
- **D6 KISMI** `ToolRuntime.config` (tags/metadata), `execution_info.run_id`, `HeadlessTool` yok.
- **D7 YOK** `TracePolicy`.

## Faz E — LangGraph çekirdeği

- **E1 YOK** Kanal modeli: anahtar başına reducer, `LastValue` eşzamanlı yazma hatası (`INVALID_CONCURRENT_GRAPH_UPDATE`), `Topic`, `EphemeralValue`, `AnyValue`, `BinaryOperatorAggregate`, `DeltaChannel`, düşük seviye `Pregel`/`NodeBuilder` API'si.
- **E2 YOK** `input_schema` / `output_schema`, özel (private) state, düğüme özel girdi şeması.
- **E3 YOK** Derlenmiş alt grafı düğüm olarak ekleme; alt graf `checkpointer=True/False`; `get_state(subgraphs=True)`.
- **E4 KISMI** `Send` payload'ı hedef düğümün state'i değil (`ctx.arg()`).
- **E5 KISMI** Koşullu kenar: config/runtime argümanı ve `path_map` sözlüğü yok; `add_sequence`, `add_node(destinations=)`, `set_node_defaults` yok.
- **E6 YOK** `Command` invoke girdisi olarak (`Command(resume=, update=, goto=)`); çalışma anında `interrupt_before/after` ve `"*"`; `interrupt(response_schema=)`.
- **E7 KISMI** Hata yönetimi: `TimeoutPolicy(idle_timeout, refresh_on)`, `heartbeat()`, tipli `NodeTimeoutError`, `Send(timeout=)`; `error_handler` ayrı görünür düğüm + JSON string; `RunControl`/`request_drain`/`GraphDrained` yok.
- **E8 KISMI** `update_state`: `as_node` çıkarımı, `END`, `task_id`, `Command` değeri yok; `bulk_update_state` yok.
- **E9 YOK** `get_graph()` (xray, ASCII, PNG), koşullu kenar etiketleri, `graph.nodes[..].invoke`, `batch`, `with_config`, `get_*_jsonschema`, `LANGGRAPH_DEFAULT_RECURSION_LIMIT`.
- **E10 KISMI** Managed values: `IsLastStep` yok, `RemainingSteps` router'dan okunamıyor; `Runtime.previous` grafta yok.
- **E11 KISMI** Önbellek: `{"cached": true}` metadata yok; anahtar SHA-256 (Python xxHash).

## Faz F — Streaming

- **F1 KISMI** v3 `stream_events`: `ProtocolEvent` zarfı; `.messages` (`.text`, `.reasoning`, `.tool_calls`), `.values`, `.output`, `.tool_calls`, `.subagents`, `.subgraphs`, `.extensions`, `.interleave`, `.interrupts` projeksiyonları; `lifecycle`/`input`/`custom:<ad>` kanalları; `StreamChannel`, `init/finalize/fail`; `ToolCallTransformer` yok.
- **F2 YOK** `checkpoints` stream modu; `tasks` modu payload taşımıyor.
- **F3 KISMI** `messages` modu: metadata (`langgraph_node`, `tags`), `nostream` filtresi yok; yalnız `ctx.generate` çağrıları yakalanıyor, state'e yazılan mesajlar yayılmıyor.
- **F4 KISMI** Ad alanı string (`"|task:ad"`), Python tuple; `subgraphs=False`, `output_keys`, `print_mode` yok.

## Faz G — Kalıcılık

- **G1 YOK** `EncryptedSerializer` / `LANGGRAPH_AES_KEY`.
- **G2 KISMI** `copy_thread`, `delete_for_runs` hiçbir backend'de yok; `prune` yalnız Postgres/Redis.
- **G3 KISMI** Python uyumu: alt graf `checkpoint_ns` formatı, fonksiyonel `@task` iç içe graf olarak (PUSH write değil), Deep Agents `FileData` formatı (düz string, binary yok).
- **G4 KISMI** Fonksiyonel API `Entrypoint`: `get_state_history`, `update_state`, `clear_cache` yok; task önbelleği compile cache'ini yoksayıyor.

## Faz H — Deep Agents

- **H1 YOK** CLI (`dcode` / `deepagents`) ve ACP sunucusu.
- **H2 KISMI** Builder: model string, `context_schema`, `state_schema`, `name`, `cache`, `debug`, `lc_agent_name`; middleware ada göre değiştirme; `ModelRefusal` zincirde yok; `response_format` stratejileri.
- **H3 KISMI** Alt agent: fork modu (üst prompt/skills/memory), tüm state'in geçişi (yalnız `files` geçiyor), `checkpoint_ns` artifact; async görevler bellekte (state kanalı yok), fork ve uzak (`graph_id`/`url`) yok.
- **H4 KISMI** Backend: `edit/grep/glob` backend düzeyinde değil, `FileInfo` (size, modified_at) yok, `upload_files` yalnız sandbox'ta, `virtual_mode=False` yok, `PolicyWrapper` yok.
- **H5 KISMI** Skills: `include_tools`, `pinned_skills`, frontmatter alanları, prompt şablonu, thread başına bir kez yükleme.
- **H6 KISMI** Profiller: `tool_description_overrides`, `ProviderProfile`, `HarnessProfileConfig`, hazır profiller.
- **H7 KISMI** Kod yorumlayıcı (`CodeInterpreterMiddleware`): `tools.*`, `fs`, `console`, persistence modları yok.
- **H8 KISMI** Multimodal: PDF dosya bloğu olarak gitmiyor; pptx, video kare örnekleme yok.
- **H9 YOK** Özetleme: `compact_conversation` aracı, `ContextOverflowError` üzerine özetle-tekrar dene, eski write/edit argümanlarını kısaltma.
- **H10 YOK** Sandbox sağlayıcıları: Modal, Vercel, AgentCore, Databricks, OpenShell.

## Faz I — MCP

- **I1 YOK** Yeni `langchain.mcp.MCPAdapter` (hedefler, `ClientGroup`, `cache_mode`).
- **I2 YOK** OAuth 2.1 (dinamik istemci kaydı); elicitation'ın interrupt olarak çalışması; `2026-07-28` protokolü / `server/discover`.

## Faz J — Sağlayıcılar

- **J1 YOK** OpenAI Responses API (web/file search, code interpreter, image gen, remote MCP, computer use, reasoning özetleri, `previous_response_id`, compaction); Batch API; strict/custom araçlar; ses çıktısı; `n>1`.
- **J2 YOK** Gemini `thinking_config`, `safety_settings`, google_search/code_execution/url_context, grounding metadata, context caching, `response_modalities`, top_p/top_k/seed.
- **J3 YOK** Anthropic `thinking` (budget/adaptive), context_management, `mcp_servers`, container, token sayma, top_k/top_p.
- **J4 YOK** Ollama `think`, `keep_alive`, `num_ctx`, `top_k`, `top_p`, `seed`; Mistral body alanı geçişi.
- **J5 KISMI** VectorStore trait: `get_by_ids`, sorgu başına native filtre, `similarity_search_by_vector`, `add_texts`, skor eşiği; hibrit arama (Qdrant, Weaviate, Pinecone, PGVectorStore, MongoDB); Pinecone MMR.
- **J6 YOK** Eksik popüler entegrasyonlar: LiteLLM, Azure AI Foundry, NVIDIA, Databricks, ChatAnthropicVertex, Cerebras; FAISS, Cosmos DB, AlloyDB/BigQuery; yerel embedding; Unstructured, Docling, Google Drive, Excel, e-posta; semantik önbellekler; MongoDB sohbet geçmişi; SQL ve Requests toolkit'leri, Python REPL, TavilyCrawl/Map; Elasticsearch/Wikipedia/MongoDB hybrid retriever'ları.

---

## Önerilen sıra

1. **Faz A** — varsayılanları Python'a eşitle (birkaç gün, en çok "neden farklı çalışıyor" sorununu çözer).
2. **Faz B** — mesaj id'leri, `RemoveMessage`/`add_messages`, `response_metadata`, standart bloklar, Usage detayları.
3. **Faz C + D** — `init_chat_model` parametreleri, profiller, structured output seçenekleri, middleware closure'ları, HITL formatı.
4. **Faz E + G** — LangGraph kanal modeli ve şemalar, alt graf düğümleri, run kontrolü, şifreleme.
5. **Faz F** — v3 streaming projeksiyonları.
6. **Faz H + I** — Deep Agents ve MCP farkları; CLI ayrı bir crate.
7. **Faz J** — sağlayıcı özellikleri (önce OpenAI Responses API, Gemini, Anthropic).
