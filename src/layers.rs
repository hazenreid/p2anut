// Optimize RAISE, LOWER and ADJUST around the fixed 24-key base.
// Numbers are fixed, the four control keys and paired symbols move as groups.
// ADJUST has a higher entry cost and five movable symbols, including complete pairs.
use anyhow::{Context, Result};
use rayon::prelude::*;
use std::path::Path;
use crate::{config::Config, corpus::CorpusStats, keycorpus::{self, FIRST_DIGIT, FIRST_SYM, KEYS, SPACE}, layout::{Layout, EMPTY, is_center_slot}, symbols::{self, Tables}};

const N: usize = 30;
const ALL: usize = 120;
const BASE: usize = 0;
const RAISE: usize = 1;
const LOWER: usize = 2;
const ADJUST: usize = 3;
const LAYER_NAMES: [&str; 4] = ["BASE", "RAISE", "LOWER", "ADJUST"];
// Digits are indexed by their value: 0 is directly to the right of 3 on the bottom row.
const FIXED_DIGITS: [u8; 10] = [89, 86, 87, 88, 76, 77, 78, 66, 67, 68];
// Left top four and left bottom three. Position 113 is the MEDIA toggle.
const ADJUST_SLOTS: [u8; 7] = [90, 91, 92, 93, 110, 111, 112];
const ADJUST_SYMBOLS: usize = 5;
const ADJUST_FIXED: [(usize, &str); 20] = [
  (95, "INS"), (96, "F7"), (97, "F8"), (98, "F9"), (99, "F12"),
  (100, "HOME"), (101, "PGDN"), (102, "PGUP"), (103, "END"),
  (105, "CAPS"), (106, "F4"), (107, "F5"), (108, "F6"), (109, "F11"),
  (113, "MEDIA"), (115, "DEL"), (116, "F1"), (117, "F2"), (118, "F3"), (119, "F10"),
];
const GROUP_PENALTY: f64 = 5.0;
const ARROWS: [(usize, &str); 4] = [(70, "LEFT"), (71, "DOWN"), (72, "UP"), (73, "RIGHT")];
// Printable IDs stay unchanged. Four extra IDs represent the movable control row.
const SPECIALS: [&str; 4] = ["TAB", "BSPC", "ESC", "ENT"];
const FIRST_SPECIAL: u8 = KEYS as u8;
const GRID_KEYS: usize = KEYS + SPECIALS.len();
const LOWER_GROUP_LEN: usize = 10 + SPECIALS.len();
type LowerPlacement = [u8; LOWER_GROUP_LEN];

fn layer(loc: u8) -> usize { loc as usize / N }
fn phys(loc: u8) -> usize { loc as usize % N }
fn is_symbol(k: u8) -> bool { (FIRST_SYM..FIRST_DIGIT).contains(&k) }
fn is_digit(k: u8) -> bool { (FIRST_DIGIT..KEYS as u8).contains(&k) }
fn fixed(loc: usize) -> Option<&'static str> {
  ARROWS.iter().chain(ADJUST_FIXED.iter()).find(|&&(p, _)| p == loc).map(|&(_, name)| name)
}
fn is_special(k: u8) -> bool { (FIRST_SPECIAL..GRID_KEYS as u8).contains(&k) }
fn lower_slots() -> Vec<u8> {
  (LOWER*N..ADJUST*N).filter(|&p| !is_center_slot(phys(p as u8)) && fixed(p).is_none()).map(|p|p as u8).collect()
}
fn lower_group_ids() -> [u8;LOWER_GROUP_LEN] {
  std::array::from_fn(|i| FIRST_DIGIT+i as u8)
}
fn tapped(a: u8, b: u8) -> bool { layer(b) != BASE && layer(a) != layer(b) }
fn held(a: u8, b: u8) -> bool { layer(b) != BASE && layer(a) == layer(b) }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct State {
  grid: [u8; ALL],
  loc: [u8; GRID_KEYS],
}
impl State {
  fn from_grid(grid: [u8; ALL]) -> Result<Self> {
    let mut loc = [EMPTY; GRID_KEYS];
    for (p, &id) in grid.iter().enumerate() {
      if id == EMPTY { continue; }
      anyhow::ensure!((id as usize) < GRID_KEYS, "invalid key id {id}");
      anyhow::ensure!(loc[id as usize] == EMPTY, "duplicate key ID {id}");
      loc[id as usize] = p as u8;
    }
    anyhow::ensure!(loc.iter().all(|&p| p != EMPTY), "layout is missing one or more printable or special keys");
    Ok(Self { grid, loc })
  }
}

#[derive(Clone)]
struct Pair {
  ids: [u8; 2],
  places: Vec<[u8; 2]>,
}

// The ten number keys never move; only the control row can move above or
// below the arrows. Keep the grouped relocation code for displaced symbols.
struct NumberShapes {
  placements: [LowerPlacement; 2],
}

impl NumberShapes {
  fn contains(&self, p: &LowerPlacement) -> bool { self.placements.contains(p) }
  fn random(&self, rng: &mut fastrand::Rng) -> LowerPlacement {
    self.placements[rng.usize(..self.placements.len())]
  }
  fn nearby(&self, current: &LowerPlacement) -> LowerPlacement {
    if *current == self.placements[0] { self.placements[1] } else { self.placements[0] }
  }
}

fn number_shapes() -> NumberShapes {
  let placements = [60u8, 80].map(|start| {
    let mut p = [EMPTY; LOWER_GROUP_LEN];
    p[..10].copy_from_slice(&FIXED_DIGITS);
    p[10..].copy_from_slice(&[start, start+1, start+2, start+3]);
    p
  });
  NumberShapes { placements }
}

#[derive(Clone)]
struct Gram { keys: [u8; 4], len: usize, weight: f64 }
struct Ngrams {
  uni: [f64; KEYS],
  grams: Vec<Gram>,
  of: [Vec<usize>; KEYS],
}
impl Ngrams {
  fn new(english: &CorpusStats, code: &CorpusStats, share: f64, rare: u32, bigram: f64, trigram: f64) -> Self {
    // 위키와 Rust가 모두 문장부호·숫자 통계를 제공하므로 전체 키에 동일한 혼합 비율 적용.
    let stats = english.mixed(code, share);
    let movable = |id: u8| id >= FIRST_SYM || (id < 26 && rare & (1 << id) != 0);
    let denom = stats.letters.iter().filter(|(c, _)| c.is_ascii_lowercase()).map(|(_, &n)| n as f64).sum::<f64>().max(1.0);
    let scale = 100.0 / denom;
    let mut uni = [0.0; KEYS];
    for (&ch, &n) in &stats.letters {
      if let Some(id) = keycorpus::char_key(ch).filter(|&id| movable(id)) { uni[id as usize] += n as f64 * scale; }
    }
    let mut bi = Vec::new();
    let mut tri = Vec::new();
    for (&(a,b), &n) in &stats.bigrams {
      if let (Some(a), Some(b)) = (keycorpus::char_key(a), keycorpus::char_key(b)) {
        if movable(a) || movable(b) { bi.push(([a,b,0,0], n as f64 * scale)); }
      }
    }
    for (&(a,b,c), &n) in &stats.trigrams {
      if let (Some(a), Some(b), Some(c)) = (keycorpus::char_key(a), keycorpus::char_key(b), keycorpus::char_key(c)) {
        if movable(a) || movable(b) || movable(c) { tri.push(([a,b,c,0], n as f64 * scale)); }
      }
    }
    // Keep every possible held transition, even when movement coverage is low.
    // Repeated rare letters are absent from the base movement statistics.
    if let Some(q) = &stats.contexts {
      for (i,&n) in q.repeats.iter().enumerate() {
        if n > 0 && movable(i as u8) { bi.push(([i as u8,i as u8,0,0], n as f64 * scale)); }
      }
    }
    symbols::trim(&mut tri, trigram);
    let needed: std::collections::HashSet<_> = tri.iter().flat_map(|&([a,b,c,_],_)| [[a,b],[b,c]]).collect();
    let all = bi.clone();
    symbols::trim(&mut bi, bigram);
    let keep: std::collections::HashSet<_> = bi.iter().map(|x| x.0).collect();
    bi = all.into_iter().filter(|&([a,b,_,_],_)|
      (movable(a) && movable(b)) || needed.contains(&[a,b]) || keep.contains(&[a,b,0,0])).collect();
    symbols::trim(&mut bi, 1.0);
    let mut grams: Vec<Gram> = bi.into_iter().map(|(keys,weight)| Gram {keys,len:2,weight})
      .chain(tri.into_iter().map(|(keys,weight)| Gram {keys,len:3,weight})).collect();
    // A run can leave a layer without a tap. Include a fixed base suffix
    // when the first redirect crosses from the layer back to BASE.
    // BASE -> non-BASE always requires a tap, so these triples and any
    // overlapping four-key correction containing them always score zero.
    // Prune only after coverage selection and bigram retention.
    grams.retain(|g| g.len == 2 || !g.keys[..g.len].windows(2).any(|w| !movable(w[0]) && movable(w[1])));
    let mut triples: Vec<_> = grams.iter().filter(|g| g.len == 3)
      .map(|g| ([g.keys[0],g.keys[1],g.keys[2]],g.weight)).collect();
    let movable_len = triples.len();
    let mut fixed = stats.clone();
    fixed.retain_base_keys();
    fixed.trim_scoring(bigram,trigram);
    for (&(a,b,c), &n) in &fixed.trigrams {
      let ids = [a,b,c].map(|ch| keycorpus::char_key(ch).unwrap());
      if !ids.iter().copied().any(movable) { triples.push((ids,n as f64 * scale)); }
    }
    triples[movable_len..].sort_by_key(|x| x.0);
    let overlap = crate::corpus::Overlaps::new(&stats, triples.iter().copied(), scale);
    for (i,edges) in overlap.after.iter().take(movable_len).enumerate() {
      let [a,b,c] = triples[i].0;
      for &(j,weight) in edges {
        let d = triples[j].0[2];
        grams.push(Gram {keys:[a,b,c,d],len:4,weight});
      }
    }
    let mut of: [Vec<usize>; KEYS] = std::array::from_fn(|_| Vec::new());
    for (i, g) in grams.iter().enumerate() {
      for &id in &g.keys[..g.len] {
        if movable(id) && of[id as usize].last() != Some(&i) { of[id as usize].push(i); }
      }
    }
    Self { uni, grams, of }
  }

  fn print_frequencies(&self, rare: u32, share: f64) {
    let mut keys:Vec<usize>=(0..KEYS).filter(|&id| id>=FIRST_SYM as usize || (id<26 && rare & (1<<id)!=0)).collect();
    keys.sort_by(|&a,&b| self.uni[b].total_cmp(&self.uni[a]).then(a.cmp(&b)));
    println!("[Layers] mixed frequency per 100 letters (Wikipedia {:.0}% / Rust {:.0}%; movable keys)", (1.0-share)*100.0,share*100.0);
    for row in keys.chunks(8) {
      println!("  {}",row.iter().map(|&id|format!("{}:{:.3}",keycorpus::key_char(id as u8),self.uni[id])).collect::<Vec<_>>().join("  "));
    }
  }
}

struct Work { mark: Vec<u32>, stamp: u32 }
impl Work { fn new(n: usize) -> Self { Self { mark: vec![0;n], stamp:0 } } }

struct Problem<'a> {
  base: &'a Layout,
  rare: u32,
  g: &'a Ngrams,
  t: &'a Tables,
  tap_cost: f64,
  adjust_entry_multiplier: f64,
  slots: Vec<u8>,
  pairs: Vec<Pair>,
  paired: [bool; KEYS],
  shapes: NumberShapes,
}

impl<'a> Problem<'a> {
  fn new(base: &'a Layout, g: &'a Ngrams, t: &'a Tables, config: &Config) -> Result<Self> {
    let rare = (0..26).filter(|&i| base.pos[i] == EMPTY).fold(0u32, |mask,i| mask | 1<<i);
    anyhow::ensure!(base.base_ok(rare) && rare.count_ones() == 3, "expected 24 outer base keys");
    let slots: Vec<u8> = (RAISE*N..LOWER*N).filter(|&p| !is_center_slot(p % N)).map(|p|p as u8)
      .chain(lower_slots()).chain(ADJUST_SLOTS).collect();
    let mut pairs = Vec::new();
    let mut paired = [false;KEYS];
    for (list, ordered) in [(&config.symbols.pairs, true), (&config.symbols.loose_pairs, false)] {
      for pair in list {
        let v: Vec<u8> = pair.chars().map(|c| keycorpus::char_key(c).filter(|&id| is_symbol(id)).context("invalid symbol pair")).collect::<Result<_>>()?;
        anyhow::ensure!(v.len()==2 && v[0]!=v[1] && !paired[v[0] as usize] && !paired[v[1] as usize], "invalid or duplicate pair {pair}");
        let ids = [v[0],v[1]];
        for &id in &ids { paired[id as usize] = true; }
        let mut places = Vec::new();
        for l in [RAISE,LOWER,ADJUST] {
          for (a,b) in symbols::placements(ordered) {
            let p = [(l*N) as u8+a,(l*N) as u8+b];
            if p.iter().all(|loc| slots.contains(loc) && !FIXED_DIGITS.contains(loc)) { places.push(p); }
          }
        }
        if !ordered {
          for &lower in &slots {
            if layer(lower) != LOWER || FIXED_DIGITS.contains(&lower) { continue; }
            let raise = (RAISE*N + phys(lower)) as u8;
            if slots.contains(&raise) {
              places.extend([[raise, lower], [lower, raise]]);
            }
          }
        }
        anyhow::ensure!(!places.is_empty(), "no legal placement for {pair}");
        pairs.push(Pair {ids,places});
      }
    }
    anyhow::ensure!((FIRST_SYM..FIRST_DIGIT).filter(|&id| !paired[id as usize]).count() >= ADJUST_SYMBOLS % 2,
      "ADJUST needs at least one unpaired symbol for its five slots");
    let tap_cost = t.eff.iter().copied().fold(f64::INFINITY, f64::min);
    Ok(Self {base,rare,g,t,tap_cost,adjust_entry_multiplier:f64::from(config.symbols.adjust_entry_multiplier),
      slots,pairs,paired,shapes:number_shapes()})
  }

  fn allowed(&self, p: u8, id: u8) -> bool {
    if id == EMPTY { return layer(p) == ADJUST; }
    match layer(p) {
      RAISE => is_symbol(id) || (id < 26 && self.rare & (1 << id) != 0),
      LOWER => is_symbol(id) || is_digit(id) || is_special(id),
      ADJUST => is_symbol(id),
      _ => false,
    }
  }

  fn valid(&self, st: &State) -> bool {
    if st.grid[..N] != self.base.slots { return false; }
    for p in N..ALL {
      if self.slots.contains(&(p as u8)) {
        if !self.allowed(p as u8,st.grid[p]) { return false; }
      } else if st.grid[p]!=EMPTY { return false; }
    }
    let lower: LowerPlacement = lower_group_ids().map(|id|st.loc[id as usize]);
    self.shapes.contains(&lower)
      && ADJUST_SLOTS.iter().filter(|&&p| is_symbol(st.grid[p as usize])).count() == ADJUST_SYMBOLS
      && self.pairs.iter().all(|p| p.places.contains(&p.ids.map(|id| st.loc[id as usize])))
  }

  fn violations(&self, st:&State) -> usize {
    // Identical alignment rules from symbols.rs, independently per layer.
    [RAISE, LOWER, ADJUST].into_iter().map(|l| {
      let p: Vec<(usize,usize)> = self.pairs.iter().filter_map(|p| {
        let [a,b] = p.ids.map(|id| st.loc[id as usize]);
        (layer(a)==l && layer(b)==l).then_some((phys(a),phys(b)))
      }).collect();
      symbols::shape_violations(&p).into_iter().sum::<usize>()
    }).sum()
  }

  fn initial(&self, rng:&mut fastrand::Rng) -> Result<State> {
    for _ in 0..256 {
      let mut grid = [EMPTY;ALL];
      grid[..N].copy_from_slice(&self.base.slots);
      let lower = self.shapes.random(rng);
      for (&id,&p) in lower_group_ids().iter().zip(&lower) { grid[p as usize]=id; }
      // Exactly two of the seven ADJUST candidates are unused; anywhere
      // else every available slot must be occupied.
      let mut adjust=ADJUST_SLOTS;
      rng.shuffle(&mut adjust);
      let blanks=&adjust[..ADJUST_SLOTS.len()-ADJUST_SYMBOLS];
      let mut ok=true;
      for pair in &self.pairs {
        let free:Vec<_>=pair.places.iter().filter(|pp| pp.iter().all(|&p| grid[p as usize]==EMPTY && !blanks.contains(&p))).collect();
        if free.is_empty() {ok=false;break;}
        let place = free[rng.usize(..free.len())];
        for i in 0..2 { grid[place[i] as usize]=pair.ids[i]; }
      }
      if !ok { continue; }
      let mut rr:Vec<u8>=self.slots.iter().copied().filter(|&p| layer(p)==RAISE && grid[p as usize]==EMPTY).collect();
      rng.shuffle(&mut rr);
      let rare:Vec<u8>=(0..26).filter(|&i| self.rare & (1<<i)!=0).collect();
      if rr.len()<rare.len() {continue;}
      for (&p,id) in rr.iter().zip(rare) {grid[p as usize]=id;}
      let mut free:Vec<_>=self.slots.iter().copied().filter(|p| !blanks.contains(p) && grid[*p as usize]==EMPTY).collect();
      let mut rest:Vec<_>=(FIRST_SYM..FIRST_DIGIT).filter(|&id| !self.paired[id as usize]).collect();
      if free.len()!=rest.len(){continue;}
      rng.shuffle(&mut free);rng.shuffle(&mut rest);
      for (p,id) in free.into_iter().zip(rest){grid[p as usize]=id;}
      let st=State::from_grid(grid)?;
      if self.valid(&st){return Ok(st);}
    }
    anyhow::bail!("cannot initialize a legal layer layout; check pair constraints")
  }

  fn locked(&self, id:u8) -> bool {
    id!=EMPTY && (is_digit(id) || is_special(id) || self.paired[id as usize])
  }

  // Move a whole group, relocating displaced singles into the vacated cells.
  // Digits or paired symbols may only be displaced as part of an explicit group.
  fn relocate(&self, st:&State, ids:&[u8], dest:&[u8]) -> Option<State> {
    let old:Vec<u8>=ids.iter().map(|&id| st.loc[id as usize]).collect();
    if old==dest{return None;}
    let vacant:Vec<u8>=old.iter().copied().filter(|p| !dest.contains(p)).collect();
    let displaced:Vec<u8>=dest.iter().copied().filter(|p| !old.contains(p)).map(|p|st.grid[p as usize]).collect();
    if vacant.len()!=displaced.len() || displaced.iter().any(|&id| self.locked(id)) {return None;}
    if ids.iter().zip(dest).any(|(&id,&p)|!self.allowed(p,id)){return None;}
    // Usually only one or two cells are displaced. Match the new vacancies
    // against allowed layer types instead of rejecting a valid permutation.
    let mut assignments=vec![EMPTY;vacant.len()];
    fn assign(p:&Problem<'_>, v:&[u8], d:&[u8], used:u16, i:usize, a:&mut [u8])->bool {
      if i==v.len(){return true;}
      for (j,&id) in d.iter().enumerate(){
        if used & (1<<j)==0 && p.allowed(v[i],id){
          a[i]=id;
          if assign(p,v,d,used|(1<<j),i+1,a){return true;}
        }
      } false
    }
    if !assign(self,&vacant,&displaced,0,0,&mut assignments){return None;}
    let mut grid=st.grid;
    for &p in &old {grid[p as usize]=EMPTY;}
    for (&id,&p) in ids.iter().zip(dest){grid[p as usize]=id;}
    for (&id,&p) in assignments.iter().zip(&vacant){grid[p as usize]=id;}
    State::from_grid(grid).ok()
  }

  // At most six symbols share Lower with the number/special group. When
  // that group changes shape, displaced paired symbols may move too, but
  // only into its vacated cells, preserving each pair's legal geometry.
  fn relocate_lower(&self,st:&State,dest:&LowerPlacement)->Option<State> {
    let ids=lower_group_ids();
    let old=ids.map(|id|st.loc[id as usize]);
    if old==*dest{return None;}
    let vacancies:Vec<u8>=old.into_iter().filter(|p|!dest.contains(p)).collect();
    let mut displaced:Vec<u8>=dest.iter().copied().filter(|p|!old.contains(p)).map(|p|st.grid[p as usize]).collect();
    if vacancies.len()!=displaced.len() || displaced.iter().any(|&id|!is_symbol(id)){return None;}
    // Most proposals need no paired-symbol changes: keep the existing
    // cheap relocation path for singles.
    if !displaced.iter().any(|&id|self.paired[id as usize]){
      return self.relocate(st,&ids,dest);
    }
    let mut loc=st.loc;
    for &id in &displaced{loc[id as usize]=EMPTY;}
    for (&id,&p) in ids.iter().zip(dest){loc[id as usize]=p;}
    // Paired symbols first to prune impossible placements quickly.
    displaced.sort_by_key(|&id|!self.paired[id as usize]);
    fn assign(p:&Problem<'_>,ids:&[u8],vacancies:&[u8],i:usize,used:u8,loc:&mut [u8;GRID_KEYS])->bool {
      if i==ids.len(){return true;}
      let id=ids[i];
      let pair=p.pairs.iter().find(|pair|pair.ids.contains(&id));
      for (j,&slot) in vacancies.iter().enumerate(){
        if used&(1<<j)!=0 {continue;}
        loc[id as usize]=slot;
        let legal=pair.is_none_or(|pair| {
          let place=pair.ids.map(|k|loc[k as usize]);
          place.contains(&EMPTY) || pair.places.contains(&place)
        });
        if legal && assign(p,ids,vacancies,i+1,used|(1<<j),loc){return true;}
        loc[id as usize]=EMPTY;
      }
      false
    }
    if !assign(self,&displaced,&vacancies,0,0,&mut loc){return None;}
    let mut grid=st.grid;
    for &p in &old{grid[p as usize]=EMPTY;}
    for (&id,&p) in ids.iter().zip(dest){grid[p as usize]=id;}
    for &id in &displaced{grid[loc[id as usize] as usize]=id;}
    State::from_grid(grid).ok()
  }

  fn propose(&self, st:&State, rng:&mut fastrand::Rng) -> Option<State> {
    let r=rng.f64();
    if r<0.72 || (self.pairs.is_empty() && r<0.9) {
      let a=self.slots[rng.usize(..self.slots.len())];let b=self.slots[rng.usize(..self.slots.len())];
      if a==b{return None;}
      let x=st.grid[a as usize];let y=st.grid[b as usize];
      if [x,y].iter().any(|&id|self.locked(id)) || !self.allowed(a,y)||!self.allowed(b,x){return None;}
      let mut grid=st.grid;grid.swap(a as usize,b as usize);
      return State::from_grid(grid).ok();
    }
    if r<0.90 && !self.pairs.is_empty() {
      let pair=&self.pairs[rng.usize(..self.pairs.len())];
      if r<0.86 || self.pairs.len()<2 {
        return self.relocate(st,&pair.ids,&pair.places[rng.usize(..pair.places.len())]);
      }
      let other=&self.pairs[rng.usize(..self.pairs.len())];
      if pair.ids==other.ids{return None;}
      let fit=|p:&Pair,loc:[u8;2]| {
        let rev=[loc[1],loc[0]];
        if p.places.contains(&loc){Some(loc)}else if p.places.contains(&rev){Some(rev)}else{None}
      };
      let p=fit(pair,other.ids.map(|id|st.loc[id as usize]))?;
      let q=fit(other,pair.ids.map(|id|st.loc[id as usize]))?;
      return self.relocate(st,&[pair.ids[0],pair.ids[1],other.ids[0],other.ids[1]],&[p[0],p[1],q[0],q[1]]);
    }
    let ids=lower_group_ids();
    let current=ids.map(|id|st.loc[id as usize]);
    self.relocate_lower(st,&self.shapes.nearby(&current))
  }

  fn effort_cost(&self,p:u8)->f64 { self.t.eff[phys(p)] }
  fn entry_cost(&self,l:usize)->f64 {
    match l { BASE=>0.0, ADJUST=>self.tap_cost*self.adjust_entry_multiplier, _=>self.tap_cost }
  }
  fn uni_cost(&self,st:&State,id:usize)->f64 {
    let p=st.loc[id];
    self.g.uni[id]*(self.effort_cost(p)+self.entry_cost(layer(p)))
  }
  fn gram_cost(&self,st:&State,g:&Gram)->f64 {
    let [a,b,c,d]=g.keys.map(|id|st.loc[id as usize]);
    let i=phys(a)*N+phys(b);
    if g.len == 4 {
      if tapped(a,b) || tapped(b,c) || tapped(c,d) { return 0.0; }
      let bc = phys(b)*N+phys(c);
      return if self.t.roll3[i*N+phys(c)] < 0.0 && self.t.roll3[bc*N+phys(d)] < 0.0 {
        -g.weight*self.t.roll[bc]
      } else { 0.0 };
    }
    if g.len==2 {
      // A held run on ADJUST saves both activation actions, just as a held
      // RAISE/LOWER run saves its single activation. Cross-layer movement
      // retains the existing skip-gram approximation (no rolling bonus).
      g.weight*((if tapped(a,b){self.t.x[i]}else{self.t.bg[i]})-(if held(a,b){self.entry_cost(layer(b))}else{0.0}))
    }else if tapped(a,b)||tapped(b,c){0.0}else{g.weight*self.t.tg[i*N+phys(c)]}
  }
  fn total(&self,st:&State)->f64 {
    (0..KEYS).map(|id|self.uni_cost(st,id)).sum::<f64>()+self.g.grams.iter().map(|g|self.gram_cost(st,g)).sum::<f64>()
  }
  fn delta(&self,old:&State,new:&State,w:&mut Work)->f64 {
    w.stamp=w.stamp.wrapping_add(1);
    if w.stamp==0{w.mark.fill(0);w.stamp=1;}
    let mut cost=0.0;
    for id in 0..KEYS {
      if old.loc[id]==new.loc[id]{continue;}
      cost+=self.uni_cost(new,id)-self.uni_cost(old,id);
      for &i in &self.g.of[id] {
        if w.mark[i]!=w.stamp {
          w.mark[i]=w.stamp;
          cost+=self.gram_cost(new,&self.g.grams[i])-self.gram_cost(old,&self.g.grams[i]);
        }
      }
    }cost
  }

  fn anneal(&self,mut st:State,rng:&mut fastrand::Rng,steps:usize)->Option<(f64,State)> {
    let mut w=Work::new(self.g.grams.len());
    let mut cost=self.total(&st);
    let mut viol=self.violations(&st);
    let mut best=(viol==0).then_some((cost,st));
    for i in 0..steps {
      if i%4096==0 && crate::SHUTDOWN.load(std::sync::atomic::Ordering::Relaxed){break;}
      let Some(next)=self.propose(&st,rng)else{continue;};
      let d=self.delta(&st,&next,&mut w);
      let v=if self.pairs.iter().any(|p|p.ids.iter().any(|&id|st.loc[id as usize]!=next.loc[id as usize])){self.violations(&next)}else{viol};
      let df=d+GROUP_PENALTY*(v as f64-viol as f64);
      let temp=3.0f64*(0.0005f64/3.0).powf(i as f64/steps.max(1) as f64);
      if df<=0.0 || rng.f64()<(-df/temp).exp(){
        st=next;cost+=d;viol=v;
        if v==0 && best.as_ref().is_none_or(|(b,_)|cost<*b-1e-9){best=Some((cost,st));}
      }
    }
    best.map(|(_,s)|(self.total(&s),s))
  }
  fn search(&self,config:&Config,seed:Option<State>)->Result<State> {
    let sa=&config.sa;
    let mut progress=crate::optimizer::BatchProgress::default();
    let mut best=seed.filter(|s|self.valid(s)&&self.violations(s)==0).map(|s|(self.total(&s),s));
    let start=std::time::Instant::now();
    let limit=sa.max_starts.min(config.symbols.layer_max_starts);
    loop {
      let n=progress.next(sa,limit);
      if n==0 { break; }
      let seeds:Vec<_>=(0..n).map(|_|fastrand::u64(..)).collect();
      let initial=if progress.starts==0{seed}else{None};
      let results:Vec<Result<Option<(f64,State)>>>=seeds.par_iter().enumerate().map(|(i,&s)|{
        let mut rng=fastrand::Rng::with_seed(s);
        let st=if i==0 && initial.is_some(){initial.unwrap()}else{self.initial(&mut rng)?};
        Ok(self.anneal(st,&mut rng,config.symbols.steps))
      }).collect();
      for r in results {
        if let Some((c,s))=r? {
          if best.is_none_or(|(b,_)| c<b) { best=Some((c,s)); }
        }
      }
      let cost=best.map(|b|b.0);
      progress.finish(n,cost);
      println!("[Layers] {}/{limit} starts, best {:.9}, stale {}/{} ({:.1}s)",
        progress.starts,cost.unwrap_or(f64::NAN),progress.stale,sa.stale_batches,start.elapsed().as_secs_f32());
      if crate::SHUTDOWN.load(std::sync::atomic::Ordering::Relaxed){break;}
    }
    best.map(|(_,s)|s).context("no valid layer layout found; increase search steps or check pair constraints")
  }

  fn report(&self,st:&State) {
    let mut effort=0.0;let mut taps=0.0;let mut sfb=0.0;let mut scissors=0.0;let mut roll=0.0;
    let mut redirects=0.0;
    let mut tap_count=[0.0;LAYER_NAMES.len()];
    for id in 0..KEYS {
      let p=st.loc[id];let f=self.g.uni[id];
      effort+=f*self.effort_cost(p);
      if layer(p)!=BASE{tap_count[layer(p)]+=f;taps+=f*self.entry_cost(layer(p));}
    }
    for g in &self.g.grams{
      if g.len == 4 { roll -= self.gram_cost(st,g); continue; }
      let [a,b,c,_]=g.keys.map(|id|st.loc[id as usize]);let i=phys(a)*N+phys(b);let w=g.weight;
      if g.len==2{
        if held(a,b){tap_count[layer(b)]-=w;taps-=w*self.entry_cost(layer(b));}
        if tapped(a,b){sfb+=w*self.t.xsfs[i];scissors+=w*self.t.xssc[i];}
        else{sfb+=w*self.t.sfb[i];scissors+=w*self.t.sc[i];roll+=w*self.t.roll[i];}
      }else if !tapped(a,b)&&!tapped(b,c){
        let j=i*N+phys(c);sfb+=w*self.t.sfs[j];scissors+=w*self.t.ssc[j];roll+=w*self.t.roll3[j];redirects+=w*self.t.redirect[j];
      }
    }
    println!("cost={:.3} effort={effort:.3} taps={taps:.3} sfb={sfb:.3} scissors={scissors:.3} roll-bonus={:.3} redirect={redirects:.3} (per 100 letters, movable-key events)",self.total(st),-roll-redirects);
    println!("layer entries: raise={:.2} lower={:.2} adjust={:.2}; pair alignment violations={}",tap_count[RAISE],tap_count[LOWER],tap_count[ADJUST],self.violations(st));
  }
}

fn text(st:&State)->String {
  let mut out=String::new();
  for (l,name) in LAYER_NAMES.iter().enumerate(){
    out.push_str(name);out.push('\n');
    for r in 0..3{
      let row:Vec<String>=(0..10).map(|c|{
        let p=l*N+r*10+c;let id=st.grid[p];
        if let Some(k)=fixed(p){k.into()}else if is_special(id){SPECIALS[(id-FIRST_SPECIAL) as usize].into()}else if id==EMPTY{"·".into()}else if id==SPACE{"␣".into()}else{keycorpus::key_char(id).to_string()}
      }).collect();
      out.push_str(&row.join(" "));out.push('\n');
    }
  }
  out
}
fn parse(s:&str)->Result<(Layout,State)> {
  let lines:Vec<_>=s.lines().filter(|l|!l.trim().is_empty()).collect();
  anyhow::ensure!(lines.len()==LAYER_NAMES.len()*4,"expected BASE, RAISE, LOWER, ADJUST with three rows each");
  let mut grid=[EMPTY;ALL];let mut base_text=String::new();
  for (l,name) in LAYER_NAMES.iter().enumerate() {
    anyhow::ensure!(lines[l*4].trim()==*name,"expected {name}");
    for r in 0..3{
      let keys:Vec<_>=lines[l*4+r+1].split_whitespace().collect();
      anyhow::ensure!(keys.len()==10,"expected ten slots per row");
      for (c,&token) in keys.iter().enumerate(){
        let p=l*N+r*10+c;
        if let Some(k)=fixed(p){anyhow::ensure!(token==k,"expected fixed key {k}");continue;}
        let id=if token=="·"{EMPTY}else if token=="␣"{SPACE}else if let Some(i)=SPECIALS.iter().position(|&k|k==token){FIRST_SPECIAL+i as u8}else{
          let mut chars=token.chars();let ch=chars.next().context("empty token")?;
          anyhow::ensure!(chars.next().is_none(),"invalid key token {token}");
          keycorpus::char_key(ch).context("invalid printable key")?
        };
        grid[p]=id;
        if l==BASE{base_text.push(if id<26{keycorpus::key_char(id)}else if id==SPACE{'_'}else{'.'});}
      }
      if l==BASE{base_text.push('\n');}
    }
  }
  Ok((Layout::parse(&base_text)?,State::from_grid(grid)?))
}
pub fn optimize(dir:&Path,config:&Config,base:&Layout,label:&str,english:&CorpusStats,code:&CorpusStats)->Result<()> {
  let rare=(0..26).filter(|&i|base.pos[i]==EMPTY).fold(0u32,|m,i|m|1<<i);
  let g=Ngrams::new(english,code,config.code_share,rare,config.bigram_coverage,config.trigram_coverage);
  g.print_frequencies(rare,config.code_share);
  let t=Tables::new(config);
  let st = search_base(dir,config,base,label,&g,&t)?;
  save_winner(dir,&st)
}

fn search_base(dir:&Path, config:&Config, base:&Layout, label:&str, g:&Ngrams, t:&Tables) -> Result<State> {
  let p=Problem::new(base,g,t,config)?;
  let out=dir.join("layers.txt");
  // 이전 파일 이름은 해당 베이스와 새 제약에 맞는 경우에만 시작점으로 사용.
  let seed=[out.clone(), dir.join(format!("layers-{label}.txt"))].into_iter()
    .filter_map(|path|std::fs::read_to_string(path).ok().and_then(|s|parse(&s).ok()))
    .find(|(b,s)| b.slots==base.slots&&p.valid(s)&&p.violations(s)==0).map(|(_,s)|s);
  let st=p.search(config,seed)?;
  anyhow::ensure!(p.valid(&st)&&p.violations(&st)==0,"optimizer returned an invalid layout");
  Ok(st)
}

fn save_winner(dir:&Path, st:&State) -> Result<()> {
  let out=dir.join("layers.txt");
  let result=text(st);
  let tmp=out.with_extension("txt.tmp");std::fs::write(&tmp,&result)?;std::fs::rename(&tmp,&out)?;
  print!("{result}");
  Ok(())
}

// Layer movement and base costs are both normalized per 100 alphabetic letters.
// Keep the last published layout intact until all selected bases have finished.
pub fn compare_bases(dir:&Path, config:&Config, bases:&[Layout], english:&CorpusStats, code:&CorpusStats, rare:u32) -> Result<()> {
  let g=Ngrams::new(english,code,config.code_share,rare,config.bigram_coverage,config.trigram_coverage);
  let t=Tables::new(config);
  let mut winner: Option<(usize,f64,State)> = None;
  let seed = fastrand::u64(..);
  for (i,base) in bases.iter().take(5).enumerate() {
    if base.total <= crate::layout::PENALTY_SCORE { continue; }
    let rank = i+1;
    println!("[Layers] base #{rank}");
    fastrand::seed(seed);
    let st = search_base(dir,config,base,&rank.to_string(),&g,&t)?;
    if crate::SHUTDOWN.load(std::sync::atomic::Ordering::Relaxed) {
      println!("[Layers] comparison interrupted; layers.txt unchanged");
      return Ok(());
    }
    let base_cost = crate::score::cost_per_100(base.total);
    let extra = Problem::new(base,&g,&t,config)?.total(&st);
    let combined = base_cost + extra;
    println!("[Layers] #{rank} base={base_cost:.4} layers={extra:.4} combined={combined:.4}");
    if winner.as_ref().is_none_or(|(_,best,_)| combined < *best) {
      winner = Some((rank,combined,st));
    }
  }
  let (rank,total,st) = winner.context("no eligible saved bases; run optimize first")?;
  println!("[Layers] best combined: base #{rank} ({total:.4})");
  save_winner(dir,&st)
}

pub fn score_files(config:&Config,files:&[String],english:&CorpusStats,code:&CorpusStats,scoring:&crate::Scoring)->Result<()> {
  let rare = scoring.arrays.rare_mask(3);
  anyhow::ensure!(!files.is_empty(),"usage: <result_path> layers-score <layers_file>...");
  let t=Tables::new(config);
  let g=Ngrams::new(english,code,config.code_share,rare,config.bigram_coverage,config.trigram_coverage);
  g.print_frequencies(rare,config.code_share);
  for f in files {
    let (mut base,st)=parse(&std::fs::read_to_string(f).with_context(||format!("reading {f}"))?)?;
    anyhow::ensure!(base.base_ok(rare),"{f}: base does not match current rare letters");
    scoring.score(&mut base);
    let p=Problem::new(&base,&g,&t,config)?;
    anyhow::ensure!(p.valid(&st)&&p.violations(&st)==0,"{f}: placement or pair-rule violation");
    println!("[{f}]");print!("{}",text(&st));p.report(&st);
    if base.total > crate::layout::PENALTY_SCORE {
      let cost = crate::score::cost_per_100(base.total);
      println!("base={cost:.4} combined={:.4}",cost+p.total(&st));
    } else { println!("combined=DISQUALIFIED"); }
  } Ok(())
}

#[cfg(test)]
mod tests{
  use super::*;
  fn cfg()->Config{crate::config::load_config(Path::new(concat!(env!("CARGO_MANIFEST_DIR"),"/config.toml"))).unwrap()}
  #[test]
  fn only_loose_pairs_can_share_a_key_across_layers() {
    let c = cfg();
    let english = crate::test_util::stats();
    let rare = english.to_arrays().rare_mask(3);
    let base = Layout::make_random_outer(rare, &[], 0);
    let code = keycorpus::KeyCorpus::new().into_stats();
    let g = Ngrams::new(&english, &code, 0.0, rare, 1.0, 1.0);
    let t = Tables::new(&c);
    let p = Problem::new(&base, &g, &t, &c).unwrap();
    assert_eq!(c.symbols.loose_pairs, ["'\"", ":;", "/\\", "+-", "!?", "|&", "$^"]);
    for pair in &p.pairs {
      let loose = c.symbols.loose_pairs.iter().any(|s|
        s.chars().map(|ch| keycorpus::char_key(ch).unwrap()).eq(pair.ids));
      for &[a,b] in &pair.places {
        if layer(a) != layer(b) {
          assert!(layer(a) <= LOWER && layer(b) <= LOWER);
          assert!(loose);
          assert_eq!(phys(a), phys(b));
          assert!(pair.places.contains(&[b,a]));
          assert!(!FIXED_DIGITS.contains(&a) && !FIXED_DIGITS.contains(&b));
        }
      }
      assert!(pair.places.contains(&[90,91]));
      assert_eq!(pair.places.contains(&[91,90]), loose);
      assert_eq!(pair.places.contains(&[90,110]), loose);
      assert!(!pair.places.contains(&[90,111]));
      assert_eq!(pair.places.contains(&[30,60]), loose);
      assert!(!pair.places.contains(&[30,61]));
      assert!(!pair.places.contains(&[30,90]));
    }
  }

  #[test]
  fn adjust_accepts_two_complete_pairs_and_one_single() {
    let mut c = cfg();
    c.symbols.loose_pairs.extend(["@#", "%*", "_=", ",."].map(String::from));
    let english = crate::test_util::stats();
    let rare = english.to_arrays().rare_mask(3);
    let base = Layout::make_random_outer(rare, &[], 0);
    let code = keycorpus::KeyCorpus::new().into_stats();
    let g = Ngrams::new(&english, &code, 0.0, rare, 1.0, 1.0);
    let t = Tables::new(&c);
    let p = Problem::new(&base, &g, &t, &c).unwrap();
    let st = p.initial(&mut fastrand::Rng::with_seed(42)).unwrap();
    assert!(p.valid(&st));
    assert_eq!(p.pairs.iter().filter(|pair|
      pair.ids.iter().all(|&id| layer(st.loc[id as usize]) == ADJUST)).count(), 2);
  }

  #[test]
  fn digits_are_fixed_and_only_control_row_moves() {
    let shapes=number_shapes();
    let slots=lower_slots();
    assert_eq!(shapes.placements.len(),2);
    for p in &shapes.placements {
      assert_eq!(p[..10], [89,86,87,88,76,77,78,66,67,68]);
      assert!(p.iter().all(|&loc|slots.contains(&loc)));
      let mut v=p.to_vec();v.sort_unstable();v.dedup();
      assert_eq!(v.len(),LOWER_GROUP_LEN);
      assert!(p[10..]==[60,61,62,63] || p[10..]==[80,81,82,83]);
      for i in 0..10 {
        let mut bad=*p;bad[i]=if p[i]==69 {79}else{69};
        assert!(!shapes.contains(&bad));
      }
      let next=shapes.nearby(p);
      assert_eq!(next[..10],p[..10]);assert_ne!(next[10..],p[10..]);
    }
    assert_eq!(fixed(100),Some("HOME"));assert_eq!(fixed(101),Some("PGDN"));
    assert_eq!(fixed(102),Some("PGUP"));assert_eq!(fixed(103),Some("END"));
    assert_eq!(fixed(113),Some("MEDIA"));
  }
  #[test]
  fn layer_frequency_uses_wikipedia_and_code_symbols() {
    let id=|c|keycorpus::char_key(c).unwrap() as usize;
    // CorpusStats rounds mixed integer counts; use sufficiently many events.
    let mut en2=keycorpus::KeyCorpus::new();let mut code2=keycorpus::KeyCorpus::new();
    keycorpus::count_text(&b"ab,9. ".repeat(100),&mut en2);
    keycorpus::count_text(&b"ab;0! ".repeat(100),&mut code2);
    let en=en2.into_stats();let code=code2.into_stats();
    let g=Ngrams::new(&en,&code,0.25,0,1.0,1.0);
    assert_eq!(g.uni[id(',')],37.5);assert_eq!(g.uni[id(';')],12.5);
    assert_eq!(g.uni[id('9')],37.5);assert_eq!(g.uni[id('0')],12.5);
    let g=Ngrams::new(&en,&code,0.0,0,1.0,1.0);
    assert_eq!(g.uni[id(',')],50.0);assert_eq!(g.uni[id(';')],0.0);
  }
  #[test]
  fn forced_taps_prune_only_zero_cost_long_grams() {
    let mut corpus=keycorpus::KeyCorpus::new();
    keycorpus::count_text(b"a,bc,def", &mut corpus);
    let stats=corpus.into_stats();
    let grams=Ngrams::new(&stats,&stats,0.0,0,1.0,1.0);
    let has=|s:&str| {
      let ids:Vec<_>=s.chars().map(|c|keycorpus::char_key(c).unwrap()).collect();
      grams.grams.iter().any(|g| g.keys[..g.len]==ids)
    };
    assert!(has("a,") && has(",bc") && has(",def"));
    assert!(!has("a,b") && !has("bc,") && !has("a,bc"));
  }
  #[test]
  fn coverage_does_not_remove_held_transitions() {
    let mut code = keycorpus::KeyCorpus::new();
    keycorpus::count_text(b"aaaa::!!::!!::::: qqq 1230", &mut code);
    let stats = code.into_stats();
    let rare = 1 << (b'q' - b'a');
    let grams = Ngrams::new(&stats,&stats,0.0,rare,0.01,0.01);
    for (a,b,n) in [('q','q',2),('1','2',1),('3','0',1),(':',':',6)] {
      let pair = [a,b].map(|c| keycorpus::char_key(c).unwrap());
      let count: f64 = grams.grams.iter().filter(|g| g.len==2 && g.keys[..2]==pair).map(|g| g.weight).sum();
      assert!((count - n as f64 * 100.0 / 7.0).abs() < 1e-6);
    }
  }

  #[test]
  fn taps_only_on_entering_or_switching_nonbase_layers(){
    assert!(!tapped(0,1));assert!(tapped(0,30));assert!(!tapped(30,31));assert!(tapped(30,60));assert!(tapped(60,30));assert!(!tapped(60,0));
    assert!(held(30,31));assert!(!held(30,60));assert!(!held(0,1));
    assert!(tapped(0,90));assert!(tapped(30,90));assert!(held(90,91));assert!(!tapped(90,91));
  }
  #[test]
  fn moves_preserve_slots_groups_and_delta(){
    let config=cfg();let english=crate::test_util::stats();
    let mut code=keycorpus::KeyCorpus::new();
    keycorpus::count_text(b"fn xyz(v:u32)->Vec<u8>{let q=1.5; x::y[0]; z++;}",&mut code);
    let code=code.into_stats();
    let rare=english.to_arrays().rare_mask(3);
    let base=Layout::make_random_outer(rare,&[],0);
    let g=Ngrams::new(&english,&code,0.25,rare,1.0,1.0);
    let t=Tables::new(&config);
    let p=Problem::new(&base,&g,&t,&config).unwrap();
    let mut rng=fastrand::Rng::with_seed(5);
    let mut st=p.initial(&mut rng).unwrap();assert!(p.valid(&st));
    let (b,s)=parse(&text(&st)).unwrap();assert_eq!(b.slots,base.slots);assert_eq!(s,st);
    assert!(SPECIALS.iter().all(|k|text(&st).contains(k)));
    let mut w=Work::new(g.grams.len());
    let mut tested=0;
    for _ in 0..2000{
      if let Some(next)=p.propose(&st,&mut rng){
        assert!(p.valid(&next));
        let d=p.delta(&st,&next,&mut w);
        assert!((d-(p.total(&next)-p.total(&st))).abs()<1e-7);
        assert_eq!(next.grid[..N],base.slots);
        assert_eq!(next.grid[N..2*N].iter().filter(|&&id|is_symbol(id)).count(),21);
        assert_eq!(next.grid[2*N..3*N].iter().filter(|&&id|is_symbol(id)).count(),6);
        assert_eq!(next.grid[3*N..].iter().filter(|&&id|is_symbol(id)).count(),5);
        assert_eq!(next.loc[FIRST_DIGIT as usize..FIRST_DIGIT as usize+10],FIXED_DIGITS);
        assert_eq!(ADJUST_SLOTS.iter().filter(|&&p|next.grid[p as usize]==EMPTY).count(),2);
        st=next;tested+=1;
      }
    }
    assert!(tested>100);
    assert_eq!(p.entry_cost(BASE),0.0);
    assert_eq!(p.entry_cost(RAISE),p.tap_cost);
    assert_eq!(p.entry_cost(LOWER),p.tap_cost);
    assert_eq!(p.entry_cost(ADJUST),2.0*p.tap_cost);
    // ADJUST's reserved function keys cannot be repurposed as symbols.
    let mut bad=text(&st).replace("MEDIA","·");
    assert!(parse(&bad).is_err());
    bad=text(&st).replace("ADJUST","MEDIA");
    assert!(parse(&bad).is_err());
  }
  #[test]
  fn default_layers_keep_the_top_rescored_base() {
    let mut config=cfg();
    config.code_share=0.0;
    config.symbols.steps=25_000;
    config.symbols.layer_max_starts=3;
    config.sa.starts_per_batch=2;
    config.sa.max_starts=8;
    config.sa.stale_batches=4;
    let dir=std::env::temp_dir().join(format!("p2anut-top-base-{}",std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let english=crate::test_util::stats();
    english.save(dir.join(&config.corpus_file).to_str().unwrap(),crate::dump::PARSER_VERSION).unwrap();
    let scoring=crate::Scoring::new(&english,None,&config);
    fastrand::seed(47);
    let bases:Vec<_>=(0..5).map(|_|Layout::make_random_outer(scoring.arrays.rare_mask(3),&[],0)).collect();
    crate::layout::save_results(&bases,dir.join(&config.result_file).to_str().unwrap()).unwrap();
    let ranked=crate::saved_results(&dir,&config,Some(&scoring)).unwrap();
    crate::cmd_layers(&dir,&config,&[]).unwrap();
    let (base,_)=parse(&std::fs::read_to_string(dir.join("layers.txt")).unwrap()).unwrap();
    assert_eq!(base.slots,ranked[0].slots);
    std::fs::remove_dir_all(&dir).unwrap();
  }

  #[test]
  fn search_outputs_a_shape_aligned_valid_layout() {
    let mut config=cfg();
    config.sa.starts_per_batch=2;
    config.sa.max_starts=8;
    config.sa.stale_batches=1;
    config.symbols.steps=25_000;
    let english=crate::test_util::stats();
    let mut code=keycorpus::KeyCorpus::new();
    keycorpus::count_text(b"fn xyz(v:u32)->Vec<u8>{let q=1.5; x::y[0]; z++;}",&mut code);
    let code=code.into_stats();
    let rare=english.to_arrays().rare_mask(3);
    let base=Layout::make_random_outer(rare,&[],0);
    let g=Ngrams::new(&english,&code,0.25,rare,1.0,1.0);
    let t=Tables::new(&config);
    let p=Problem::new(&base,&g,&t,&config).unwrap();
    fastrand::seed(47);
    let st=p.search(&config,None).unwrap();
    assert!(p.valid(&st));
    assert_eq!(p.violations(&st),0);
    let before=p.total(&st);
    let again=p.search(&config,Some(st)).unwrap();
    assert!(p.total(&again)<=before+1e-8);
    let dir=std::env::temp_dir().join(format!("p2anut-layers-output-{}",std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("layers-1.txt"),text(&again)).unwrap();
    optimize(&dir,&config,&base,"1",&english,&code).unwrap();
    let result=std::fs::read_to_string(dir.join("layers.txt")).unwrap();
    let (b,result)=parse(&result).unwrap();
    assert_eq!(b.slots,base.slots);
    assert!(p.valid(&result)&&p.violations(&result)==0);
    std::fs::remove_dir_all(&dir).unwrap();
  }

}
