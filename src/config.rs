use std::path::Path;
use std::time::Duration;
use anyhow::Context;
use serde::Deserialize;

#[derive(Deserialize, Clone)]
pub struct Weights {
  pub gap: f32,
  pub row: f32,
  pub center: f32,
  pub outroll: f32,
  #[serde(default = "default_long_sfb")]
  pub two_row_sfb: f32,
  // 예전의 redirect 배율은 [costs]의 redirect로 옮김 (설정 파일에 남아 있어도 무시됨)
  // 검지 없는 리다이렉트(나쁜 리다이렉트) 배율. [costs]의 redirect에 곱함. 1(기본) = 구분 없음
  #[serde(default = "default_one")]
  pub bad_redirect: f32,
  // 롤(바이그램·트라이그램)에서 행이 바뀔 때마다 곱하는 값. 없으면 row와 같음 (row는 SFB/scissors의 행 페널티에도 쓰임)
  #[serde(default)]
  pub roll_row: Option<f32>,
  // 나쁜 방향 하프 시저스(인접 손가락, 한 줄 차이, 긴 손가락이 더 아래 행) 페널티 배율.
  // 이 바이그램은 풀 시저스처럼 롤이 아닌 시저스로 분류되고, 같은 식(effort 합 × (1 + row × 행차이))에 곱함
  #[serde(default)]
  pub half_scissors: f32,
  // 편한 방향 풀 시저스(긴 손가락이 위, 예: 중지 윗줄 + 검지 아랫줄) 페널티 배율. 나쁜 방향은 1.0.
  // 1(기본) = 방향 구분 없음 (예전 동작)
  #[serde(default = "default_one")]
  pub full_scissors_good: f32,
  // 스킵 풀 시저스(1·3번 키가 인접 손가락 두 줄 차이) 페널티 배율. 풀 시저스 식에 곱함. 0(기본) = 끔
  #[serde(default)]
  pub skip_scissors: f32,
  #[serde(default = "default_contortion")]
  pub contortion: f32,
  #[serde(default = "default_wide_scissors")]
  pub wide_scissors: f32,
  #[serde(default = "default_wide_scissors_good")]
  pub wide_scissors_good: f32,
  #[serde(default = "default_far_scissors")]
  pub far_scissors: f32,
  #[serde(default = "default_far_scissors_good")]
  pub far_scissors_good: f32,
  #[serde(default = "default_return_roll")]
  pub return_roll: f32,
  #[serde(default = "default_skip_half_scissors")]
  pub skip_half_scissors: f32,
  #[serde(default = "default_skip_lateral")]
  pub skip_lateral: f32,
  #[serde(default = "default_one")]
  pub roll_index_middle: f32,
  #[serde(default = "default_one")]
  pub roll_index_ring: f32,
  #[serde(default = "default_roll_index_pinky")]
  pub roll_index_pinky: f32,
  #[serde(default = "default_one")]
  pub roll_middle_ring: f32,
  #[serde(default = "default_roll_middle_pinky")]
  pub roll_middle_pinky: f32,
  #[serde(default = "default_roll_ring_pinky")]
  pub roll_ring_pinky: f32,

  // 같은 손가락 스킵그램(1·3번 키가 같은 손가락, 가운데는 다른 손가락) 페널티 배율. SFB와 같은 식에 곱해 sfb 항목에 더함.
  // 1(기본) = SFB와 같은 무게 (예전 동작)
  #[serde(default = "default_one")]
  pub sfs: f32,
  // 같은 키 스킵그램(1·3번이 같은 글자, 예: ere, iti) 배율. 같은 글자는 어느 배열에서나 같은 키라 배열로 피할 수 없고,
  // 감점이 그 키의 노력값만 한 번 더 세는 셈이 됨. SFB도 같은 키 연속(ll)은 세지 않음. 없으면 sfs와 같음 (예전 동작)
  #[serde(default)]
  pub sfs_same_key: Option<f32>,
}

fn default_contortion() -> f32 { 0.3 }
fn default_wide_scissors() -> f32 { 0.25 }
fn default_wide_scissors_good() -> f32 { 0.1 }
fn default_far_scissors() -> f32 { 0.15 }
fn default_far_scissors_good() -> f32 { 0.05 }
fn default_return_roll() -> f32 { 0.65 }
fn default_skip_half_scissors() -> f32 { 0.25 }
fn default_skip_lateral() -> f32 { 0.2 }
fn default_roll_index_pinky() -> f32 { 0.95 }
fn default_roll_middle_pinky() -> f32 { 0.9 }
fn default_roll_ring_pinky() -> f32 { 0.85 }
fn default_long_sfb() -> f32 { 1.25 }
fn default_one() -> f32 { 1.0 }

impl Weights {
  pub fn roll_row(&self) -> f32 { self.roll_row.unwrap_or(self.row) }
  pub fn sfs_same_key(&self) -> f32 { self.sfs_same_key.unwrap_or(self.sfs) }
}

// 총점의 기준값: 모든 항목을 "검지 홈 행 키 한 번 = 1" 단위의 비용으로 바꿔 그대로 더함.
// 대표 사건 한 번이 검지 홈 행 키 몇 번을 누르는 만큼인지.
// 나머지 사건은 [weights]의 세부 배율(행·간격·방향·sfs·bad_redirect 등)로 이 값에서 자동으로 정해짐
#[derive(Deserialize, Clone, Debug)]
pub struct Costs {
  // 키 노력값 배율 (1 = 노력값 표 그대로)
  #[serde(default = "default_one")]
  pub effort: f32,
  // SFB 한 번 (왼손 검지 홈 → 검지 윗줄)
  #[serde(default = "default_cost_sfb")]
  pub sfb: f32,
  // 나쁜 방향 풀 시저스 한 번 (중지 아랫줄 → 검지 윗줄)
  #[serde(default = "default_cost_full_scissors")]
  pub full_scissors: f32,
  // 안쪽 롤 한 번으로 아끼는 양 (중지 홈 → 검지 홈)
  #[serde(default = "default_cost_inroll")]
  pub inroll: f32,
  // 리다이렉트 한 번 (홈 행 약지 → 검지 → 중지). 같은 손 세 글자가 방향을 꺾으면 안의 두 쌍은 롤로 치지 않고
  // 이 비용만 매김. 노력값이 큰 키·손가락 간격·행 이동이 있을수록 커지고, 검지가 없으면 bad_redirect 배
  #[serde(default = "default_cost_redirect")]
  pub redirect: f32,
  // 가운데 열로 옆으로 뻗기(LSB) 한 번 (중지 홈 → 가운데 홈). 같은 손에서 가운데 열 키와 다른 손가락 키를 잇따라 치는 경우.
  // 다른 LSB는 두 키의 노력값 합과 행 이동(1 + row × 행 차이)에 비례. scissors 항목에 들어감.
  // 없으면 예전 동작 (노력값 합 × center × 행 배율을 시저스와 같은 단위로: 지금 설정이면 약 12.6)
  #[serde(default)]
  pub lateral: Option<f32>,
}

fn default_cost_sfb() -> f32 { 2.5 }
fn default_cost_full_scissors() -> f32 { 8.0 }
fn default_cost_inroll() -> f32 { 2.0 }
fn default_cost_redirect() -> f32 { 1.0 }

// 키마다의 노력값 (검지 홈 = 1.0 기준). 왼손 새끼 → 약지 → 중지 → 검지 → 가운데 열 순서로 5칸씩, 오른손은 좌우 대칭.
// 노력값 비용(글자 빈도 × 노력값)에 쓰이고, SFB·시저스·롤·리다이렉트의 크기도 키 노력값 합에 따라 달라짐.
// [costs]의 대표 사건 비용은 이 표를 바꿔도 그대로 유지됨 (대표 사건 기준으로 다시 맞추므로)
#[derive(Deserialize, Clone, Debug, PartialEq)]
pub struct EffortGrid {
  #[serde(default = "default_effort_top")]
  pub top: [f32; 5],
  #[serde(default = "default_effort_home")]
  pub home: [f32; 5],
  #[serde(default = "default_effort_bottom")]
  pub bottom: [f32; 5],
}

fn default_effort_top() -> [f32; 5] { [2.4, 1.3, 1.1, 1.3, 3.5] }
fn default_effort_home() -> [f32; 5] { [1.6, 1.1, 1.0, 1.0, 3.0] }
fn default_effort_bottom() -> [f32; 5] { [2.2, 1.5, 1.3, 1.1, 4.0] }

impl Default for EffortGrid {
  fn default() -> Self { Self { top: default_effort_top(), home: default_effort_home(), bottom: default_effort_bottom() } }
}

impl EffortGrid {
  // 3행 × 10열 전체 (오른손은 왼손을 좌우로 뒤집어 채움)
  pub fn grid(&self) -> [[f32; 10]; 3] {
    let row = |half: &[f32; 5]| {
      let mut r = [0.0f32; 10];
      for (c, &v) in half.iter().enumerate() { r[c] = v; r[9 - c] = v; }
      r
    };
    [row(&self.top), row(&self.home), row(&self.bottom)]
  }
}

impl Default for Costs {
  fn default() -> Self {
    Self {
      effort: 1.0, sfb: default_cost_sfb(), full_scissors: default_cost_full_scissors(),
      inroll: default_cost_inroll(), redirect: default_cost_redirect(), lateral: None,
    }
  }
}

#[derive(Deserialize, Clone)]
pub struct SaParams {
  pub max_no_improve: usize,
  // 초기 온도: 평균적인 악화 이동을 이 확률로 수락하도록 샘플링해서 결정 (0 = 담금질 끔, 개선만 수락)
  #[serde(default)]
  pub accept_start: f64,
  // Phase 2 스텝마다 온도에 곱하는 냉각 계수
  #[serde(default = "default_cooling")]
  pub cooling: f64,
  // 엘리트마다 무작위 배열에서 시작하는 담금질을 이만큼씩 묶어 동시에 돌림 (최소 시작 횟수이기도 함)
  #[serde(default = "default_starts_per_batch")]
  pub starts_per_batch: usize,
  // 첫 유효 배치 이후 최고 기록이 바뀌지 않은 연속 배치 수
  #[serde(default = "default_stale_batches")]
  pub stale_batches: usize,
  // 시작 횟수 상한
  #[serde(default = "default_max_starts")]
  pub max_starts: usize,
}

fn default_cooling() -> f64 { 0.998 }
fn default_starts_per_batch() -> usize { 40 }
fn default_stale_batches() -> usize { 3 }
fn default_max_starts() -> usize { 2000 }
fn default_bigram_coverage() -> f64 { 0.99 }
fn default_trigram_coverage() -> f64 { 0.97 }
fn default_sample() -> f64 { 1.0 }
fn default_true() -> bool { true }
fn default_min_home_diff() -> u32 { 1 }

#[derive(Deserialize, Clone)]
pub struct Config {
  pub corpus_file: String,
  // 글자 배열 코퍼스에 섞을 러스트 코드의 비율 (글자 수 기준, 0~1). 0(기본) = 위키 영어만. 코드는 [code]의 크레이트를
  // 위키와 같은 규칙으로 센 것 (code.letters.bin). 결과 파일은 비율과 상관없이 하나 (result_file)
  #[serde(default)]
  pub code_share: f64,
  pub result_file: String,
  pub elites: usize,
  // 각 손이 맡아야 할 최소 입력 비율. 이 위면 감점 없음, 아래면 hand_penalty로 감점 (hand_hard_limit 아래는 실격).
  // 예전 이름 min_left_usage(왼손 하한만)도 받지만 이제 양손에 적용됨
  #[serde(alias = "min_left_usage")]
  pub min_hand_usage: f32,
  // 이 비율보다 적게 치는 손이 있으면 실격. 없으면 min_hand_usage와 같음 (예전 동작: 기준 아래는 바로 실격)
  #[serde(default)]
  pub hand_hard_limit: Option<f32>,
  // min_hand_usage보다 모자란 손에 매기는 감점: 글자 100개당 hand_penalty × (모자란 %p)²
  #[serde(default = "default_one")]
  pub hand_penalty: f32,
  // 검지, 중지, 약지, 새끼 순서. 양손에 대칭 적용.
  #[serde(default = "default_finger_limits")]
  pub finger_limits: [f64; 4],
  #[serde(default)]
  pub finger_penalty: f64,
  // 엘리트끼리 홈행(양손 비중심 8칸) 글자가 최소 몇 개 달라야 하는지 (1 = 조합만 다르면 됨)
  #[serde(default = "default_min_home_diff")]
  pub min_home_diff: u32,
  // 덤프 앞쪽 N개 문서만 분석 (0 = 전체). 앞쪽은 오래된 문서라 편향되므로 빠른 확인용. 고른 표본은 wikipedia_sample
  #[serde(default)]
  pub wikipedia_limit: usize,
  // 문서 표본 비율 (0 초과 1 이하). 제목 해시로 덤프 전체에서 고르게 뽑음. 1(기본) = 전부
  #[serde(default = "default_sample")]
  pub wikipedia_sample: f64,
  // 덤프 주소. 문자열 하나 또는 목록(공식·미러). {date}는 최신 완성 enwiki 날짜판으로 치환.
  pub wikipedia_dump_url: UrlList,
  // true면 덤프를 result_path 아래에 먼저 받아 두고 파일에서 분석. 파일 이름은 URL의 마지막 부분
  // (날짜판 URL을 바꾸면 파일 이름도 바뀌어서 예전 덤프를 새 것으로 착각하지 않음)
  #[serde(default)]
  pub wikipedia_download: bool,
  // 다 받은 덤프를 Wikimedia가 공개하는 SHA-1(<wiki>-<날짜>-sha1sums.txt)과 비교. 기본 true
  #[serde(default = "default_true")]
  pub wikipedia_verify: bool,
  // 여러 미러에서 덩어리를 나눠 동시에 받기 (미러마다 연결 하나, 같은 서버의 여러 주소는 하나만,
  // 가장 빠른 곳의 20% 미만은 예비). false면 가장 빠른 한 곳에서 받다가 계속 실패하면 다음 곳으로. 기본 true
  #[serde(default = "default_true")]
  pub wikipedia_parallel_download: bool,
  // 난수 시드. 없으면 실행마다 새로 뽑아 출력하므로, 그 값을 넣으면 같은 실행을 재현할 수 있음
  #[serde(default)]
  pub seed: Option<u64>,
  // 받아 둘 덤프 파일 이름(result_path 기준)을 직접 정할 때만. 설정하면 wikipedia_download와 상관없이 파일로 받음.
  // 끊기면 이어받기, 이미 있으면 다운로드 없이 사용. 둘 다 없으면 스트리밍(병렬·이어서 분석 불가)
  #[serde(default)]
  pub wikipedia_dump_file: Option<String>,
  // 최적화에 쓸 빅그램·트라이그램의 누적 빈도 비율 (1.0 = 전부). 코퍼스 파일에는 전체를 저장하고 불러올 때 적용
  #[serde(default = "default_bigram_coverage")]
  pub bigram_coverage: f64,
  #[serde(default = "default_trigram_coverage")]
  pub trigram_coverage: f64,
  // 예전 설정의 space_key는 없어짐: 스페이스는 항상 배열의 한 칸(27번째 키). 설정에 남아 있어도 무시됨
  pub weights: Weights,
  // 예전 설정의 score_normalization, [rates]는 더 이상 쓰지 않으며 남아 있어도 무시됨
  #[serde(default)]
  pub costs: Costs,
  #[serde(default)]
  pub effort: EffortGrid,
  pub sa: SaParams,
  // 예전 설정의 [ga](유전 알고리즘)는 더 이상 쓰지 않으며 남아 있어도 무시됨
  // 러스트 코드 코퍼스 (analyze-code): 글자 배열(code_share)과 심볼 레이어가 같이 씀. 없으면 기본값
  #[serde(default)]
  pub code: CodeConfig,
  // 심볼 레이어 최적화 (symbols 명령). 없으면 기본값
  #[serde(default)]
  pub symbols: SymbolsConfig,
}

// 러스트 코드 코퍼스
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct CodeConfig {
  // 코드 코퍼스 파일 (analyze-code가 만듦, result_path 기준)
  pub corpus_file: String,
  // 코드 코퍼스로 쓸 크레이트. crates.io에서 각각 최신 안정 버전만 받음 (의존성은 받지 않음). 크레이트마다 같은 무게
  pub crates: Vec<String>,
}

impl Default for CodeConfig {
  fn default() -> Self {
    Self {
      corpus_file: "code.bin".into(),
      // 라이브러리 20개 + 프로그램 20개 (고른 규칙은 config.toml)
      crates: ["tauri", "sway-core", "typst-layout", "bevy_ecs", "parcel-resolver", "polars-plan", "servo", "swc", "tokio", "surrealdb",
        "yew", "jj-lib", "egui", "iced_widget", "pingora-http", "tree-sitter", "rocket", "turso", "actix-web", "oxc_ast",
        "deno", "uv", "ripgrep", "alacritty", "bat", "starship", "yazi-scheduler", "sniffnet", "zoxide", "just",
        "mise", "rustfs", "zellij", "git-delta", "atuin", "fnm", "difftastic", "eza", "gitui", "rustpython-codegen"]
        .iter().map(|s| (*s).to_string()).collect(),
    }
  }
}

impl CodeConfig {
  pub fn validate(&self) -> anyhow::Result<()> {
    if self.crates.is_empty() { anyhow::bail!("code.crates must name at least one crate"); }
    if let Some(n) = self.crates.iter().find(|n| n.is_empty() || !n.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')) {
      anyhow::bail!("code.crates holds an invalid crate name {n:?}");
    }
    if self.corpus_file.is_empty() { anyhow::bail!("code.corpus_file must not be empty"); }
    Ok(())
  }
}

// 심볼 레이어: 기호 32개를 원샷 심볼 레이어 30칸과 베이스 배열의 빈칸에 배치
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct SymbolsConfig {
  // 베이스 빈칸에 둔 기호의 추가 노력값 (같은 자리 노력값에 더함). 원샷 탭 비용(노력값 표의 가장 작은 값)보다 크면
  // RAISE를 우선하되 심볼별 빈도와 이동 비용에 따라 BASE에 2개 또는 3개를 배치
  pub base_slot_extra: f32,
  // 같은 레이어와 같은 행에서 한 손의 서로 다른 손가락으로 입력. 여는 기호가 왼쪽에 옴.
  pub pairs: Vec<String>,
  // 담금질 한 번의 이동 횟수 (여러 번 시작하는 규칙은 [sa]의 starts_per_batch, stale_batches, max_starts)
  pub steps: usize,
  // 레이어와 구형 symbols 명령의 상한. BASE 탐색 횟수에는 영향을 주지 않음.
  pub layer_max_starts: usize,
  // 예전 자리 (이제 [code]의 corpus_file, crates). 남아 있으면 옮기라고 알려 줌
  #[serde(rename = "code_corpus_file")]
  old_corpus_file: Option<toml::Value>,
  #[serde(rename = "code_crates")]
  old_crates: Option<toml::Value>,
}

impl Default for SymbolsConfig {
  fn default() -> Self {
    Self {
      base_slot_extra: 3.0,
      pairs: ["()", "[]", "{}", "<>"].iter().map(|s| (*s).to_string()).collect(),
      steps: 3_000_000,
      layer_max_starts: 400,
      old_corpus_file: None,
      old_crates: None,
    }
  }
}

impl SymbolsConfig {
  pub fn validate(&self) -> anyhow::Result<()> {
    let sym = |c: char| c.is_ascii_punctuation();
    if self.old_corpus_file.is_some() || self.old_crates.is_some() {
      anyhow::bail!("[symbols] code_corpus_file and code_crates moved to [code] as corpus_file and crates");
    }
    if self.base_slot_extra < 0.0 { anyhow::bail!("symbols.base_slot_extra must be non-negative"); }
    if self.layer_max_starts == 0 { anyhow::bail!("symbols.layer_max_starts must be > 0"); }
    if self.steps == 0 { anyhow::bail!("symbols.steps must be > 0"); }
    let mut seen = String::new();
    for p in &self.pairs {
      let cs: Vec<char> = p.chars().collect();
      if cs.len() != 2 || cs[0] == cs[1] || !cs.iter().all(|&c| sym(c)) {
        anyhow::bail!("symbols pairs must be two different ASCII symbols, found {p:?}");
      }
      if let Some(c) = cs.iter().find(|c| seen.contains(**c)) { anyhow::bail!("symbol {c:?} is in more than one pair"); }
      seen.extend(cs);
    }
    Ok(())
  }
}

#[derive(Deserialize, Clone, Debug)]
#[serde(untagged)]
pub enum UrlList {
  One(String),
  Many(Vec<String>),
}

// URL의 마지막 경로 부분 (쿼리·조각 제외)
fn url_file_name(url: &str) -> Option<&str> {
  let path = url.split(['?', '#']).next()?;
  path.rsplit('/').next().filter(|s| !s.is_empty())
}

const WIKI_INDEX: &str = "https://dumps.wikimedia.org/enwiki/";
const WIKI_DATE: &str = "{date}";
const WIKI_FILE: &str = "enwiki-{date}-pages-articles-multistream.xml.bz2";

// 공식 디렉터리에서 날짜판 링크만 모아 최신순으로 정렬.
fn dump_dates(index: &str) -> Vec<&str> {
  let mut dates: Vec<&str> = index.split("href=").skip(1).filter_map(|link| {
    let quote = link.chars().next()?;
    if quote != '"' && quote != '\'' { return None; }
    let date = link[1..].split(quote).next()?.strip_suffix('/')?;
    (date.len() == 8 && date.bytes().all(|b| b.is_ascii_digit())).then_some(date)
  }).collect();
  dates.sort_unstable_by(|a, b| b.cmp(a));
  dates.dedup();
  dates
}

// 해당 파일이 완성되어 공식 SHA-1 목록에 올라온 날짜만 선택.
fn latest_dump_date(index: &str, mut checksum: impl FnMut(&str) -> anyhow::Result<Option<String>>) -> anyhow::Result<String> {
  for date in dump_dates(index) {
    let Some(sums) = checksum(date)? else { continue; };
    let file = WIKI_FILE.replace(WIKI_DATE, date);
    if sums.lines().any(|line| {
      let mut fields = line.split_whitespace();
      matches!((fields.next(), fields.next()), (Some(hash), Some(name))
        if name == file && hash.len() == 40 && hash.bytes().all(|b| b.is_ascii_hexdigit()))
    }) {
      return Ok(date.to_string());
    }
  }
  anyhow::bail!("no completed enwiki multistream dump found on the official Wikimedia server")
}

fn resolve_latest_date() -> anyhow::Result<String> {
  println!("[Wikipedia Dump] Looking for the latest completed enwiki dump");
  let client = reqwest::blocking::Client::builder()
    .timeout(Duration::from_secs(30))
    .user_agent("KeyboardLayoutOptimizer/1.0 (corpus builder)")
    .build()?;
  let index = client.get(WIKI_INDEX).send()?.error_for_status()?.text()
    .context("reading Wikimedia dump index")?;
  latest_dump_date(&index, |date| {
    let url = format!("{WIKI_INDEX}{date}/enwiki-{date}-sha1sums.txt");
    let response = client.get(&url).send().with_context(|| format!("getting {url}"))?;
    if response.status() == reqwest::StatusCode::NOT_FOUND { return Ok(None); }
    Ok(Some(response.error_for_status()?.text()?))
  })
}

fn default_finger_limits() -> [f64; 4] { [0.22, 0.20, 0.17, 0.12] }

impl Config {
  pub fn hand_hard_limit(&self) -> f32 { self.hand_hard_limit.unwrap_or(self.min_hand_usage) }

  // 비어 있지 않은 덤프 주소들 (적은 순서대로)
  pub fn dump_urls(&self) -> Vec<String> {
    let all = match &self.wikipedia_dump_url {
      UrlList::One(u) => vec![u.clone()],
      UrlList::Many(v) => v.clone(),
    };
    all.into_iter().map(|u| u.trim().to_string()).filter(|u| !u.is_empty()).collect()
  }

  pub fn uses_latest_dump(&self) -> bool {
    self.dump_urls().iter().any(|u| u.contains(WIKI_DATE))
  }

  // 실제 분석/다운로드 직전에만 날짜를 확인. 이미 지정해 둔 로컬 파일은 네트워크 없이 사용.
  pub fn resolve_dump(&self, result_path: Option<&Path>) -> anyhow::Result<Self> {
    self.resolve_dump_with(result_path, resolve_latest_date)
  }

  fn resolve_dump_with(&self, result_path: Option<&Path>, latest: impl FnOnce() -> anyhow::Result<String>) -> anyhow::Result<Self> {
    let mut resolved = self.clone();
    if !self.uses_latest_dump() { return Ok(resolved); }
    if let (Some(root), Some(file)) = (result_path, &self.wikipedia_dump_file) {
      if root.join(file).is_file() { return Ok(resolved); }
      anyhow::bail!("wikipedia_dump_file does not exist: {}; unset it to download the latest dump to a dated file", root.join(file).display());
    }
    let date = latest()?;
    println!("[Wikipedia Dump] Latest completed snapshot: {date}");
    resolved.wikipedia_dump_url = UrlList::Many(self.dump_urls().into_iter().map(|url| url.replace(WIKI_DATE, &date)).collect());
    resolved.validate()?;
    Ok(resolved)
  }

  // 덤프를 받아 둘 로컬 경로. None이면 스트리밍
  pub fn dump_path(&self, result_path: &Path) -> Option<std::path::PathBuf> {
    match &self.wikipedia_dump_file {
      Some(file) => Some(result_path.join(file)),
      None if self.wikipedia_download && !self.uses_latest_dump() => self.dump_urls().first().and_then(|u| url_file_name(u)).map(|f| result_path.join(f)),
      None => None,
    }
  }

  pub fn validate(&self) -> anyhow::Result<()> {
    if !self.finger_penalty.is_finite() || self.finger_penalty < 0.0
      || self.finger_limits.iter().any(|&x| !(0.0..=1.0).contains(&x)) {
      anyhow::bail!("finger_penalty must be finite and non-negative, finger_limits must be in 0..=1");
    }
    if self.min_home_diff == 8 && self.elites > 3 {
      anyhow::bail!("at most three disjoint eight-key home rows fit on a 27-key base");
    }
    if self.elites == 0 { anyhow::bail!("elites must be > 0"); }
    if !(1..=8).contains(&self.min_home_diff) { anyhow::bail!("min_home_diff must be in 1..=8"); }
    let urls = self.dump_urls();
    if urls.is_empty() && self.wikipedia_dump_file.is_none() {
      anyhow::bail!("wikipedia_dump_url must not be empty (unless wikipedia_dump_file is set)");
    }
    if self.uses_latest_dump() && urls.iter().any(|url| url_file_name(url) != Some(WIKI_FILE)) {
      anyhow::bail!("automatic latest wikipedia_dump_url entries must all end with {WIKI_FILE}");
    }
    // 여러 주소는 같은 파일이어야 함 (중간에 주소를 바꿔 이어받으므로)
    if let Some(first) = urls.first() {
      let name = url_file_name(first);
      if let Some(other) = urls.iter().find(|u| url_file_name(u) != name) {
        anyhow::bail!("all wikipedia_dump_url entries must end with the same file name ({first} vs {other})");
      }
    }
    if self.wikipedia_dump_file.as_deref() == Some("") { anyhow::bail!("wikipedia_dump_file must not be empty"); }
    if self.wikipedia_download && self.wikipedia_dump_file.is_none() && urls.first().and_then(|u| url_file_name(u)).is_none() {
      anyhow::bail!("wikipedia_download needs a wikipedia_dump_url that ends with a file name");
    }
    if !(self.wikipedia_sample > 0.0 && self.wikipedia_sample <= 1.0) {
      anyhow::bail!("wikipedia_sample must be in (0.0, 1.0]");
    }
    for (name, v) in [("bigram_coverage", self.bigram_coverage), ("trigram_coverage", self.trigram_coverage)] {
      if !(v > 0.0 && v <= 1.0) { anyhow::bail!("{name} must be in (0.0, 1.0]"); }
    }
    let w = &self.weights;
    if !w.two_row_sfb.is_finite() || w.two_row_sfb < 0.0 {
      anyhow::bail!("weights.two_row_sfb must be finite and non-negative");
    }
    if !(0.0..=1.0).contains(&w.return_roll) {
      anyhow::bail!("weights.return_roll must be in 0..=1");
    }
    for (name, v) in [
      ("contortion", w.contortion),
      ("wide_scissors", w.wide_scissors),
      ("wide_scissors_good", w.wide_scissors_good),
      ("far_scissors", w.far_scissors),
      ("far_scissors_good", w.far_scissors_good),
      ("skip_half_scissors", w.skip_half_scissors),
      ("skip_lateral", w.skip_lateral),
      ("roll_index_middle", w.roll_index_middle),
      ("roll_index_ring", w.roll_index_ring),
      ("roll_index_pinky", w.roll_index_pinky),
      ("roll_middle_ring", w.roll_middle_ring),
      ("roll_middle_pinky", w.roll_middle_pinky),
      ("roll_ring_pinky", w.roll_ring_pinky),
    ] {
      anyhow::ensure!(v.is_finite() && v >= 0.0, "weights.{name} must be finite and non-negative");
    }
    if w.gap < 0.0 || w.row < 0.0 || w.center < 0.0 || w.outroll < 0.0 || w.roll_row() < 0.0 || w.half_scissors < 0.0 || w.full_scissors_good < 0.0 || w.skip_scissors < 0.0 || w.sfs < 0.0 || w.sfs_same_key() < 0.0 || w.bad_redirect < 0.0 {
      anyhow::bail!("weights.gap, row, roll_row, center, outroll, half_scissors, full_scissors_good, skip_scissors, sfs, sfs_same_key, bad_redirect must be non-negative");
    }
    let c = &self.costs;
    if c.effort < 0.0 || c.sfb < 0.0 || c.full_scissors < 0.0 || c.inroll < 0.0 || c.redirect < 0.0 || c.lateral.is_some_and(|v| v < 0.0) {
      anyhow::bail!("costs.effort, sfb, full_scissors, inroll, redirect, lateral must be non-negative");
    }
    // LSB는 scissors 항목에 시저스 단위로 들어가므로, 시저스 기준값이 0이면 lateral을 나타낼 수 없음
    if c.lateral.is_some_and(|v| v > 0.0) && c.full_scissors <= 0.0 {
      anyhow::bail!("costs.lateral needs costs.full_scissors > 0 (lateral stretches are counted in scissors units)");
    }
    if self.effort.grid().iter().flatten().any(|&v| !(v > 0.0 && v.is_finite())) {
      anyhow::bail!("every [effort] value must be a positive number");
    }
    if c.effort + c.sfb + c.full_scissors + c.inroll <= 0.0 {
      anyhow::bail!("at least one cost must be > 0");
    }
    let sa = &self.sa;
    if !(0.0..=0.5).contains(&self.min_hand_usage) {
      anyhow::bail!("min_hand_usage must be between 0.0 and 0.5 (applies to each hand)");
    }
    if !(0.0..=self.min_hand_usage).contains(&self.hand_hard_limit()) {
      anyhow::bail!("hand_hard_limit must be between 0.0 and min_hand_usage");
    }
    if self.hand_penalty < 0.0 { anyhow::bail!("hand_penalty must be non-negative"); }
    if sa.max_no_improve == 0 { anyhow::bail!("sa.max_no_improve must be > 0"); }
    if !(0.0..1.0).contains(&sa.accept_start) { anyhow::bail!("sa.accept_start must be in [0.0, 1.0)"); }
    if !(sa.cooling > 0.0 && sa.cooling <= 1.0) { anyhow::bail!("sa.cooling must be in (0.0, 1.0]"); }
    if sa.starts_per_batch == 0 || sa.stale_batches == 0 { anyhow::bail!("sa.starts_per_batch and sa.stale_batches must be > 0"); }
    if sa.max_starts < sa.starts_per_batch { anyhow::bail!("sa.max_starts must be >= sa.starts_per_batch"); }
    if !(0.0..=1.0).contains(&self.code_share) { anyhow::bail!("code_share must be in 0.0..=1.0"); }
    self.code.validate()?;
    self.symbols.validate()
  }
}

pub fn load_config(path: &Path) -> anyhow::Result<Config> {
  let content = std::fs::read_to_string(path)?;
  let config: Config = toml::from_str(&content)?;
  config.validate()?;
  Ok(config)
}

#[cfg(test)]
mod tests {
  use super::*;

  fn config(extra: &str) -> Config {
    let base = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/config.toml")).unwrap();
    // 기본 config.toml에서 덤프·커버리지 항목을 빼고 테스트할 값만 넣음
    let mut table: toml::Table = toml::from_str(&base).unwrap();
    table.retain(|k, _| !k.starts_with("wikipedia_") && !k.ends_with("_coverage"));
    table.extend(toml::from_str::<toml::Table>(extra).unwrap());
    toml::Value::Table(table).try_into().unwrap()
  }

  #[test]
  fn older_weight_tables_get_roll_and_skip_defaults() {
    let w: Weights = toml::from_str("gap=0.9\nrow=0.97\ncenter=2.5\noutroll=0.7").unwrap();
    assert_eq!([w.contortion, w.wide_scissors, w.wide_scissors_good, w.far_scissors, w.far_scissors_good], [0.30, 0.25, 0.10, 0.15, 0.05]);
    assert_eq!([w.return_roll, w.skip_half_scissors, w.skip_lateral], [0.65, 0.25, 0.20]);
    assert_eq!([w.roll_index_middle, w.roll_index_ring, w.roll_middle_ring], [1.0; 3]);
    assert_eq!([w.roll_index_pinky, w.roll_middle_pinky, w.roll_ring_pinky], [0.95, 0.90, 0.85]);
  }

  #[test]
  fn latest_dump_skips_incomplete_newest_and_checks_exact_file() {
    let html = r#"<a href="20260101/">old</a><a href="20260301/">new</a><a href='20260201/'>middle</a><a href="latest/">latest</a>"#;
    let mut checked = Vec::new();
    let chosen = latest_dump_date(html, |date| {
      checked.push(date.to_owned());
      Ok(Some(format!("{}  enwiki-{date}-{}.xml.bz2", "a".repeat(40),
        if date == "20260301" { "pages-meta-history" } else { "pages-articles-multistream" })))
    }).unwrap();
    assert_eq!(chosen, "20260201");
    assert_eq!(checked, ["20260301", "20260201"]);
    assert!(latest_dump_date(html, |_| Ok(None)).is_err());
    assert!(latest_dump_date(html, |_| anyhow::bail!("network unavailable")).is_err());
  }

  #[test]
  fn resolves_every_mirror_to_the_same_dated_file() {
    let c = config(r#"
wikipedia_dump_url = ["https://a.org/enwiki/{date}/enwiki-{date}-pages-articles-multistream.xml.bz2", "https://b.org/enwiki/{date}/enwiki-{date}-pages-articles-multistream.xml.bz2"]
wikipedia_download = true
"#);
    c.validate().unwrap();
    assert_eq!(c.dump_path(Path::new("/r")), None);
    let resolved = c.resolve_dump_with(Some(Path::new("/r")), || Ok("20260401".into())).unwrap();
    assert_eq!(resolved.dump_urls(), vec![
      "https://a.org/enwiki/20260401/enwiki-20260401-pages-articles-multistream.xml.bz2",
      "https://b.org/enwiki/20260401/enwiki-20260401-pages-articles-multistream.xml.bz2"
    ]);
    assert_eq!(resolved.dump_path(Path::new("/r")), Some(Path::new("/r/enwiki-20260401-pages-articles-multistream.xml.bz2").to_path_buf()));
    assert!(!resolved.uses_latest_dump());
    let pinned = resolved.resolve_dump_with(None, || panic!("pinned URLs must not fetch the index")).unwrap();
    assert_eq!(pinned.dump_urls(), resolved.dump_urls());
    let mut local = c.clone();
    local.wikipedia_dump_file = Some("Cargo.toml".into());
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let local = local.resolve_dump_with(Some(root), || panic!("local file must not fetch the index")).unwrap();
    assert_eq!(local.dump_path(root), Some(root.join("Cargo.toml")));
  }

  #[test]
  fn dump_path_comes_from_url_or_explicit_file() {
    let root = Path::new("/r");
    let c = config("wikipedia_dump_url = \"https://m.org/enwiki/20261001/enwiki-20261001-pages-articles-multistream.xml.bz2?x=1\"\nwikipedia_download = true");
    assert_eq!(c.dump_path(root), Some(root.join("enwiki-20261001-pages-articles-multistream.xml.bz2")));
    c.validate().unwrap();
    let c = config("wikipedia_dump_url = \"https://m.org/a.xml.bz2\"\nwikipedia_dump_file = \"mine.bz2\"");
    assert_eq!(c.dump_path(root), Some(root.join("mine.bz2")));
    let c = config("wikipedia_dump_url = \"https://m.org/a.xml.bz2\"");
    assert_eq!(c.dump_path(root), None);
    assert_eq!((c.wikipedia_limit, c.wikipedia_sample, c.bigram_coverage, c.trigram_coverage), (0, 1.0, 0.99, 0.97));
  }

  #[test]
  fn dump_url_accepts_one_or_many() {
    let c = config("wikipedia_dump_url = [\"https://a.org/d/x.xml.bz2\", \" \", \"https://b.org/mirror/d/x.xml.bz2\"]\nwikipedia_download = true");
    assert_eq!(c.dump_urls(), vec!["https://a.org/d/x.xml.bz2", "https://b.org/mirror/d/x.xml.bz2"]);
    assert_eq!(c.dump_path(Path::new("/r")), Some(Path::new("/r").join("x.xml.bz2")));
    c.validate().unwrap();
    // 파일 이름이 다른 주소가 섞이면 거부
    let c = config("wikipedia_dump_url = [\"https://a.org/d/x.xml.bz2\", \"https://b.org/d/y.xml.bz2\"]");
    assert!(c.validate().unwrap_err().to_string().contains("same file name"));
    assert!(config("wikipedia_dump_url = []").validate().is_err());
  }

  #[test]
  fn old_scoring_settings_are_ignored() {
    // 예전 설정 파일의 score_normalization, [rates]가 남아 있어도 읽히고 [costs] 기본값을 씀
    let url = "wikipedia_dump_url = \"https://m.org/a.xml.bz2\"\n";
    let mut table: toml::Table = toml::from_str(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/config.toml")).unwrap()).unwrap();
    table.remove("costs");
    table.extend(toml::from_str::<toml::Table>(&format!("{url}score_normalization = \"iqr\"\n[rates]\neffort = 0.2\nsfb = 0.2\nrolling = 0.3\nscissors = 0.3\n")).unwrap());
    // 예전의 [weights] redirect 배율도 무시
    table.get_mut("weights").unwrap().as_table_mut().unwrap().insert("redirect".into(), toml::Value::Float(-2.0));
    let c: Config = toml::Value::Table(table).try_into().unwrap();
    c.validate().unwrap();
    assert_eq!((c.costs.sfb, c.costs.full_scissors, c.costs.inroll, c.costs.effort, c.costs.redirect), (2.5, 8.0, 2.0, 1.0, 1.0));
  }

  #[test]
  fn hand_limits_default_to_old_behavior() {
    let url = "wikipedia_dump_url = \"https://m.org/a.xml.bz2\"\n";
    let mut base: toml::Table = toml::from_str(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/config.toml")).unwrap()).unwrap();
    base.retain(|k, _| !k.starts_with("wikipedia_") && !k.starts_with("hand_"));
    let with = |extra: &str| -> Config {
      let mut t = base.clone();
      t.extend(toml::from_str::<toml::Table>(&format!("{url}{extra}")).unwrap());
      toml::Value::Table(t).try_into().unwrap()
    };
    // 지정하지 않으면 실격 기준 = min_hand_usage (예전 동작)
    let c = with("");
    assert_eq!(c.hand_hard_limit(), c.min_hand_usage);
    c.validate().unwrap();
    let c = with("hand_hard_limit = 0.40\nhand_penalty = 2.0");
    assert_eq!((c.hand_hard_limit(), c.hand_penalty), (0.40, 2.0));
    c.validate().unwrap();
    // 실격 기준은 감점 기준보다 클 수 없음
    assert!(with("hand_hard_limit = 0.47").validate().is_err());
    assert!(with("hand_penalty = -1.0").validate().is_err());
  }

  #[test]
  fn effort_grid_defaults_and_mirroring() {
    // 기본값은 예전 고정값과 같음
    let g = EffortGrid::default().grid();
    assert_eq!(g, [
      [2.4, 1.3, 1.1, 1.3, 3.5, 3.5, 1.3, 1.1, 1.3, 2.4],
      [1.6, 1.1, 1.0, 1.0, 3.0, 3.0, 1.0, 1.0, 1.1, 1.6],
      [2.2, 1.5, 1.3, 1.1, 4.0, 4.0, 1.1, 1.3, 1.5, 2.2],
    ]);
    // [effort]가 없으면 기본값, 일부 행만 있으면 그 행만 바뀜
    let base: toml::Table = toml::from_str(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/config.toml")).unwrap()).unwrap();
    let with = |extra: &str| -> Result<Config, toml::de::Error> {
      let mut t = base.clone();
      t.remove("effort");
      t.extend(toml::from_str::<toml::Table>(extra).unwrap());
      toml::Value::Table(t).try_into()
    };
    assert_eq!(with("").unwrap().effort, EffortGrid::default());
    let c = with("[effort]\nhome = [2.0, 1.2, 1.0, 1.0, 2.5]").unwrap();
    assert_eq!(c.effort.grid()[1], [2.0, 1.2, 1.0, 1.0, 2.5, 2.5, 1.0, 1.0, 1.2, 2.0]);
    assert_eq!(c.effort.top, default_effort_top());
    c.validate().unwrap();
    // 0 이하는 거부, 5칸이 아니면 읽기 실패
    assert!(with("[effort]\ntop = [2.4, 1.3, 0.0, 1.3, 3.5]").unwrap().validate().is_err());
    assert!(with("[effort]\ntop = [2.4, 1.3, 1.1, 1.3]").is_err());
  }

  #[test]
  fn validate_rejects_bad_sample_and_coverage() {
    let url = "wikipedia_dump_url = \"https://m.org/a.xml.bz2\"\n";
    assert!(config(&format!("{url}wikipedia_sample = 0.0")).validate().is_err());
    assert!(config(&format!("{url}wikipedia_sample = 1.5")).validate().is_err());
    assert!(config(&format!("{url}wikipedia_sample = 0.1")).validate().is_ok());
    assert!(config(&format!("{url}trigram_coverage = 0.0")).validate().is_err());
    assert!(config(&format!("{url}bigram_coverage = 1.0")).validate().is_ok());
    assert!(config("wikipedia_dump_url = \"https://m.org/\"\nwikipedia_download = true").validate().is_err());
  }

  #[test]
  fn stale_batches_default_and_validation() {
    let mut c = config("wikipedia_dump_url = \"https://m.org/a.xml.bz2\"\n[sa]\nmax_no_improve = 1500\nstop_after_hits = 1");
    assert_eq!(c.sa.stale_batches, 3);
    c.validate().unwrap();
    c.sa.stale_batches = 0;
    assert!(c.validate().is_err());
  }

  #[test]
  fn obsolete_center_setting_is_ignored() {
    let url = "wikipedia_dump_url = \"https://m.org/a.xml.bz2\"\n";
    assert!(config(&format!("{url}center_rare = 3")).validate().is_ok());
  }

  #[test]
  fn symbols_and_code_sections_defaults_and_validation() {
    let url = "wikipedia_dump_url = \"https://m.org/a.xml.bz2\"\n";
    // [symbols]·[code]가 없으면 기본값, 일부만 적으면 나머지는 기본값
    let mut t: toml::Table = toml::from_str(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/config.toml")).unwrap()).unwrap();
    t.remove("symbols");
    t.remove("code");
    t.extend(toml::from_str::<toml::Table>(url).unwrap());
    let c: Config = toml::Value::Table(t).try_into().unwrap();
    c.validate().unwrap();
    assert_eq!(c.symbols.pairs, ["()", "[]", "{}", "<>"]);
    assert_eq!((c.code.crates.len(), c.code.crates[0].as_str()), (40, "tauri"));
    let c = config(&format!("{url}[code]\ncrates = [\"syn\"]\n[symbols]\nsteps = 5\n"));
    c.validate().unwrap();
    assert_eq!(c.symbols.layer_max_starts, 400);
    assert_eq!((c.code.crates.len(), c.code.corpus_file.as_str(), c.symbols.base_slot_extra, c.symbols.steps), (1, "code.bin", 3.0, 5));
    // config.toml의 값은 기본값과 같음
    let file = config(url);
    assert_eq!(format!("{:?}", file.symbols), format!("{:?}", SymbolsConfig::default()));
    assert_eq!(format!("{:?}", file.code), format!("{:?}", CodeConfig::default()));
    for bad in [r#"pairs = ["(("]"#, r#"pairs = ["()", "(]"]"#, "steps = 0", "layer_max_starts = 0", "base_slot_extra = -1.0", r#"pairs = ["(1"]"#] {
      assert!(config(&format!("{url}[symbols]\n{bad}\n")).validate().is_err(), "{bad}");
    }
    for bad in ["crates = []", r#"crates = ["a/b"]"#, "corpus_file = \"\""] {
      assert!(config(&format!("{url}[code]\n{bad}\n")).validate().is_err(), "{bad}");
    }
    // 예전 자리([symbols])에 남은 코드 코퍼스 설정은 옮기라고 알려 줌
    let err = config(&format!("{url}[symbols]\ncode_crates = [\"syn\"]\n")).validate().unwrap_err().to_string();
    assert!(err.contains("moved to [code]"), "{err}");
  }

  #[test]
  fn code_share_is_a_share_and_keeps_one_result_file() {
    let url = "wikipedia_dump_url = \"https://m.org/a.xml.bz2\"\n";
    // config.toml은 코드를 25% 섞고, 결과 파일 이름에는 비율을 붙이지 않음
    let c = config(url);
    assert_eq!((c.code_share, c.result_file.as_str()), (0.25, "result-base27.bin"));
    for bad in ["code_share = -0.1", "code_share = 1.5"] { assert!(config(&format!("{url}{bad}")).validate().is_err(), "{bad}"); }
    assert!(config(&format!("{url}code_share = 1.0")).validate().is_ok());
  }

  #[test]
  fn lateral_needs_a_scissors_unit() {
    let mut c = config("wikipedia_dump_url = \"https://m.org/a.xml.bz2\"\n");
    c.costs.lateral = Some(9.6);
    c.validate().unwrap();
    c.costs.full_scissors = 0.0;
    assert!(c.validate().unwrap_err().to_string().contains("costs.lateral"));
    c.costs.lateral = Some(0.0);
    c.validate().unwrap();
    c.costs.lateral = Some(-1.0);
    assert!(c.validate().is_err());
    c.costs.lateral = None;
    c.validate().unwrap();
  }
}
