// The letter layout is frozen before any symbols are assigned.
use std::path::Path;
use anyhow::{Context, Result};
use crate::{config::Config, corpus::CorpusStats, layout::Layout, symbols::{Ngrams, Problem, Tables, parse_text}};

fn grams(config: &Config, english: &CorpusStats, code: &CorpusStats) -> Ngrams {
  Ngrams::new(&english.mixed(code, config.code_share), config.bigram_coverage, config.trigram_coverage)
}

pub fn optimize(dir: &Path, config: &Config, bases: &[Layout], english: &CorpusStats, code: &CorpusStats) -> Result<()> {
  let g = grams(config, english, code);
  let t = Tables::new(config);
  let out = dir.join("layers.txt");
  let previous = std::fs::read_to_string(&out).ok().and_then(|s| parse_text(&s).ok());
  let seed = fastrand::u64(..);
  let mut winner: Option<(f64, String)> = None;
  for base in bases {
    if bases.len() > 1 && base.total <= crate::layout::PENALTY_SCORE { continue; }
    let problem = Problem::new(&t, &g, base, &config.symbols)?;
    let start = previous.as_ref().filter(|(b, _)| b.slots == base.slots)
      .and_then(|(_, placed)| problem.state_of(placed).ok())
      .filter(|st| problem.broken_pairs(st).is_empty());
    fastrand::seed(seed);
    let (cost, st, _, _) = problem.search(config, config.symbols.steps, start);
    if crate::SHUTDOWN.load(std::sync::atomic::Ordering::Relaxed) { return Ok(()); }
    if !problem.broken_pairs(&st).is_empty() { continue; }
    let total = crate::score::cost_per_100(base.total) + cost;
    if winner.as_ref().is_none_or(|(best, _)| total < *best) {
      winner = Some((total, problem.to_text(base, &st)));
    }
  }
  let (_, text) = winner.context("no valid layout; run optimize for a 27-key base or increase symbol search steps")?;
  let tmp = out.with_extension("txt.tmp");
  std::fs::write(&tmp, &text)?;
  std::fs::rename(tmp, out)?;
  print!("{text}");
  Ok(())
}

pub fn score_files(config: &Config, files: &[String], english: &CorpusStats, code: &CorpusStats, scoring: &crate::Scoring) -> Result<()> {
  anyhow::ensure!(!files.is_empty(), "usage: <result_path> layers-score <layers_file>...");
  let g = grams(config, english, code);
  let t = Tables::new(config);
  for f in files {
    let (mut base, placed) = parse_text(&std::fs::read_to_string(f).with_context(|| format!("reading {f}"))?)?;
    scoring.score(&mut base);
    let p = Problem::new(&t, &g, &base, &config.symbols)?;
    let st = p.state_of(&placed)?;
    let broken = p.broken_pairs(&st);
    anyhow::ensure!(broken.is_empty(), "{f}: invalid pairs: {}", broken.join(" "));
    println!("[{f}]");
    print!("{}", p.to_text(&base, &st));
    p.print_report(&st);
    println!("combined cost: {:.4}", crate::score::cost_per_100(base.total) + p.total(&st));
  }
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn symbol_weights_mix_both_sources_and_ignore_digits() {
    let mut config = crate::config::load_config(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/config.toml"))).unwrap();
    config.code_share = 0.25;
    let mut english = CorpusStats::new();
    english.letters.extend([('a', 100), ('.', 8), ('1', 40)]);
    let mut code = CorpusStats::new();
    code.letters.extend([('b', 200), (';', 40), ('2', 100)]);
    // 75% of 8 plus 25% of 20 presses per 100 letters.
    assert_eq!(grams(&config, &english, &code).symbol_presses(), 11.0);
  }

  #[test]
  fn layers_keep_the_top_base_and_write_only_base_and_raise() {
    let mut config = crate::config::load_config(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/config.toml"))).unwrap();
    config.code_share = 0.0;
    config.symbols.steps = 60_000;
    config.symbols.layer_max_starts = 4;
    let dir = std::env::temp_dir().join(format!("p2anut-top-base-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let english = crate::test_util::stats();
    english.save(dir.join(&config.corpus_file).to_str().unwrap(), crate::dump::PARSER_VERSION).unwrap();
    let scoring = crate::Scoring::new(&english, None, &config);
    fastrand::seed(47);
    let bases: Vec<_> = (0..5).map(|_| Layout::make_random(&scoring.arrays.keys, &[], 0)).collect();
    crate::layout::save_results(&bases, dir.join(&config.result_file).to_str().unwrap()).unwrap();
    let ranked = crate::saved_results(&dir, &config, Some(&scoring)).unwrap();
    let file = dir.join("layers.txt");
    std::fs::write(&file, "old incompatible layout").unwrap();
    crate::cmd_layers(&dir, &config, &[]).unwrap();
    let text = std::fs::read_to_string(&file).unwrap();
    let rows: Vec<_> = text.lines().collect();
    assert_eq!(rows.len(), 8);
    assert_eq!((rows[0], rows[4]), ("BASE", "RAISE"));
    let (base, placed) = parse_text(&text).unwrap();
    assert_eq!(base.slots, ranked[0].slots);
    assert!((2..=3).contains(&placed.iter().filter(|(_, tap)| !tap).count()));
    crate::cmd_layers_score(&dir, &config, &[file.display().to_string()]).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
  }
}
