// Joint optimization of the 24-key base and its two one-shot layers.
// Numeric and paired-symbol groups move atomically; all other movable keys are
// evaluated with the original physical cost tables and layer-transition costs.
use anyhow::{Context, Result};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;
use crate::{config::Config, corpus::CorpusStats, keycorpus::{self, FIRST_DIGIT, FIRST_SYM, KEYS, SPACE}, layout::{Layout, EMPTY, is_center_slot}, symbols::{self, Tables}};

const N: usize = 30;
const ALL: usize = 90;
const BASE: usize = 0;
const RAISE: usize = 1;
const LOWER: usize = 2;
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
fn arrow(loc: usize) -> Option<&'static str> { ARROWS.iter().find(|&&(p, _)| p == loc).map(|&(_, name)| name) }
fn is_special(k: u8) -> bool { (FIRST_SPECIAL..GRID_KEYS as u8).contains(&k) }
fn lower_slots() -> Vec<u8> {
  (LOWER*N..ALL).filter(|&p| !is_center_slot(phys(p as u8)) && arrow(p).is_none()).map(|p|p as u8).collect()
}
fn special_rows() -> Vec<[u8;4]> {
  [0,1,2].into_iter().flat_map(|r| [0,6].into_iter().map(move |c| (LOWER*N+r*10+c) as u8))
    .filter(|&p| arrow(p as usize).is_none()).map(|p|[p,p+1,p+2,p+3]).collect()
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
      anyhow::ensure!(loc[id as usize] == EMPTY, "duplicate key {:?}", keycorpus::key_char(id));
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

// Three families: one-hand 3×3 + 0, two-hand straight row + 9/0,
// and two-hand straight row + 5/0. The two hands independently reverse
// their direction; the extras are unconstrained except for the fixed arrows
// and the four-key special row. Catalogues are sampled with equal family
// probability, not proportional to the number of geometric variations.
struct NumberShapes {
  families: [Vec<LowerPlacement>;3],
  local: HashMap<[u8;10],Vec<LowerPlacement>>,
}

impl NumberShapes {
  fn core(p: &LowerPlacement, family: usize) -> [u8;10] {
    let mut core: [u8;10] = p[..10].try_into().unwrap();
    core[0] = EMPTY;
    if family==1 {core[9]=EMPTY;}
    if family==2 {core[5]=EMPTY;}
    core
  }
  fn add(&mut self, family: usize, digits: [u8;10], rows: &[[u8;4]]) {
    for row in rows {
      if row.iter().any(|p|digits.contains(p)) {continue;}
      let mut p=[EMPTY;LOWER_GROUP_LEN];
      p[..10].copy_from_slice(&digits);
      p[10..].copy_from_slice(row);
      self.families[family].push(p);
    }
  }
  fn contains(&self, p: &LowerPlacement) -> bool {
    self.families.iter().any(|family|family.binary_search(p).is_ok())
  }
  fn random(&self, rng:&mut fastrand::Rng) -> LowerPlacement {
    let family=&self.families[rng.usize(..self.families.len())];
    family[rng.usize(..family.len())]
  }
  fn nearby(&self, current: &LowerPlacement, rng:&mut fastrand::Rng) -> LowerPlacement {
    // Frequent local moves tune 0, the other spare digit and the special row
    // without continually disturbing the eight/nine ordered digits.
    if rng.bool() {
      for family in 0..3 {
        if let Some(choices)=self.local.get(&Self::core(current,family)) {
          return choices[rng.usize(..choices.len())];
        }
      }
    }
    self.random(rng)
  }
}

fn number_shapes() -> NumberShapes {
  let slots=lower_slots();
  let rows=special_rows();
  let mut shapes=NumberShapes {families:std::array::from_fn(|_|Vec::new()),local:HashMap::new()};
  // 3×3 occupies three consecutive columns and all three rows. The fixed
  // left-home arrows rule out a left-hand 3×3, so only the right survives.
  for first_col in [0,1,6,7] {
    for vertical_reverse in [false,true] {
      for horizontal_reverse in [false,true] {
        let mut digits=[EMPTY;10];
        for n in 1..=9 {
          let (r,c)=((n-1)/3,(n-1)%3);
          let r=if vertical_reverse {2-r}else{r};
          let c=first_col+if horizontal_reverse {2-c}else{c};
          digits[n]=(LOWER*N+r*10+c) as u8;
        }
        if digits[1..].iter().any(|p|!slots.contains(p)){continue;}
        for &zero in &slots {
          if digits[1..].contains(&zero){continue;}
          digits[0]=zero;
          shapes.add(0,digits,&rows);
        }
      }
    }
  }
  // 8 ordered digits across a single row. Either hand may contain the lower
  // half of the sequence; each hand can be inroll or outroll independently.
  for (family,extra) in [(1,9usize),(2,5usize)] {
    let first=[1usize,2,3,4];
    let second=if extra==9 {[5usize,6,7,8]}else{[6usize,7,8,9]};
    for r in 0..3 {
      let row:Vec<u8>=[0,1,2,3,6,7,8,9].into_iter().map(|c|(LOWER*N+r*10+c) as u8).collect();
      if row.iter().any(|p|!slots.contains(p)){continue;}
      for swap_hands in [false,true] {
        let (left,right)=if swap_hands {(second,first)}else{(first,second)};
        for left_reverse in [false,true] {
          for right_reverse in [false,true] {
            let mut digits=[EMPTY;10];
            for i in 0..4 {
              digits[left[i]]=row[if left_reverse{3-i}else{i}];
              digits[right[i]]=row[4+if right_reverse{3-i}else{i}];
            }
            for &zero in &slots {
              if row.contains(&zero){continue;}
              for &other in &slots {
                if other==zero || row.contains(&other){continue;}
                digits[0]=zero;
                digits[extra]=other;
                shapes.add(family,digits,&rows);
              }
            }
          }
        }
      }
    }
  }
  for (family,placements) in shapes.families.iter_mut().enumerate() {
    placements.sort_unstable();
    placements.dedup();
    for &p in placements.iter() {
      shapes.local.entry(NumberShapes::core(&p,family)).or_default().push(p);
    }
  }
  shapes
}

#[derive(Clone)]
struct Gram { keys: [u8; 3], len: usize, weight: f64 }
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
        if movable(a) || movable(b) { bi.push(([a,b,0], n as f64 * scale)); }
      }
    }
    for (&(a,b,c), &n) in &stats.trigrams {
      if let (Some(a), Some(b), Some(c)) = (keycorpus::char_key(a), keycorpus::char_key(b), keycorpus::char_key(c)) {
        if movable(a) || movable(b) || movable(c) { tri.push(([a,b,c], n as f64 * scale)); }
      }
    }
    symbols::trim(&mut bi, bigram);
    symbols::trim(&mut tri, trigram);
    let grams: Vec<Gram> = bi.into_iter().map(|(keys,weight)| Gram {keys,len:2,weight})
      .chain(tri.into_iter().map(|(keys,weight)| Gram {keys,len:3,weight})).collect();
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
  base_extra: f64,
  zero_off_home_extra: f64,
  slots: Vec<u8>,
  pairs: Vec<Pair>,
  paired: [bool; KEYS],
  shapes: NumberShapes,
}

impl<'a> Problem<'a> {
  fn new(base: &'a Layout, g: &'a Ngrams, t: &'a Tables, config: &Config) -> Result<Self> {
    let rare = (0..26).filter(|&i| base.pos[i] == EMPTY).fold(0u32, |mask,i| mask | 1<<i);
    anyhow::ensure!(base.base_ok(rare) && rare.count_ones() == 3, "expected 24 outer base keys");
    let slots: Vec<u8> = (0..ALL).filter(|&p| {
      if p < N { is_center_slot(p) }
      else { !is_center_slot(p % N) && arrow(p).is_none() }
    }).map(|p| p as u8).collect();
    let mut pairs = Vec::new();
    let mut paired = [false;KEYS];
    for (list, ordered) in [(&config.symbols.pairs, true), (&config.symbols.loose_pairs, false)] {
      for pair in list {
        let v: Vec<u8> = pair.chars().map(|c| keycorpus::char_key(c).filter(|&id| is_symbol(id)).context("invalid symbol pair")).collect::<Result<_>>()?;
        anyhow::ensure!(v.len()==2 && v[0]!=v[1] && !paired[v[0] as usize] && !paired[v[1] as usize], "invalid or duplicate pair {pair}");
        let ids = [v[0],v[1]];
        for &id in &ids { paired[id as usize] = true; }
        let mut places = Vec::new();
        for l in [RAISE,LOWER] {
          for (a,b) in symbols::placements(ordered) {
            let p = [(l*N) as u8+a,(l*N) as u8+b];
            if p.iter().all(|loc| slots.contains(loc)) { places.push(p); }
          }
        }
        anyhow::ensure!(!places.is_empty(), "no legal placement for {pair}");
        pairs.push(Pair {ids,places});
      }
    }
    let tap_cost = t.eff.iter().copied().fold(f64::INFINITY, f64::min);
    Ok(Self {base,rare,g,t,tap_cost,base_extra:f64::from(config.symbols.base_slot_extra),zero_off_home_extra:f64::from(config.symbols.zero_off_home_extra),slots,pairs,paired,shapes:number_shapes()})
  }

  fn allowed(&self, p: u8, id: u8) -> bool {
    if id == EMPTY { return layer(p) == BASE; }
    match layer(p) {
      BASE => is_symbol(id) && !self.paired[id as usize],
      RAISE => is_symbol(id) || (id < 26 && self.rare & (1 << id) != 0),
      LOWER => is_symbol(id) || is_digit(id) || is_special(id),
      _ => false,
    }
  }

  fn valid(&self, st: &State) -> bool {
    if !self.base.slots.iter().enumerate().all(|(p,&id)| id == EMPTY || st.grid[p] == id) { return false; }
    for p in 0..ALL {
      if self.slots.contains(&(p as u8)) {
        if !self.allowed(p as u8,st.grid[p]) { return false; }
      } else if p>=N && st.grid[p]!=EMPTY { return false; }
    }
    let lower: LowerPlacement = lower_group_ids().map(|id|st.loc[id as usize]);
    self.shapes.contains(&lower)
      && self.pairs.iter().all(|p| p.places.contains(&p.ids.map(|id| st.loc[id as usize])))
  }

  fn violations(&self, st:&State) -> usize {
    // Identical alignment rules from symbols.rs, independently per layer.
    [RAISE, LOWER].into_iter().map(|l| {
      let p: Vec<(usize,usize)> = self.pairs.iter().filter_map(|p| {
        let [a,b] = p.ids.map(|id| st.loc[id as usize]);
        (layer(a)==l).then_some((phys(a),phys(b)))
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
      let mut ok=true;
      for pair in &self.pairs {
        let free:Vec<_>=pair.places.iter().filter(|pp| pp.iter().all(|&p| grid[p as usize]==EMPTY)).collect();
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
      // The single spare slot is always a base inner position.
      let inner:Vec<u8>=self.slots.iter().copied().filter(|&p| layer(p)==BASE).collect();
      let blank=inner[rng.usize(..inner.len())];
      let mut free:Vec<_>=self.slots.iter().copied().filter(|&p| p!=blank && grid[p as usize]==EMPTY).collect();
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
    self.relocate_lower(st,&self.shapes.nearby(&current,rng))
  }

  fn effort_cost(&self,id:usize,p:u8)->f64 {
    self.t.eff[phys(p)]+if layer(p)==BASE {self.base_extra} else {0.0}
      + if id==FIRST_DIGIT as usize && phys(p)/10!=1 {self.zero_off_home_extra}else{0.0}
  }
  fn uni_cost(&self,st:&State,id:usize)->f64 {
    let p=st.loc[id];
    self.g.uni[id]*(self.effort_cost(id,p)+if layer(p)==BASE{0.0}else{self.tap_cost})
  }
  fn gram_cost(&self,st:&State,g:&Gram)->f64 {
    let [a,b,c]=g.keys.map(|id|st.loc[id as usize]);
    let i=phys(a)*N+phys(b);
    if g.len==2 {
      g.weight*((if tapped(a,b){self.t.x[i]}else{self.t.bg[i]})-(if held(a,b){self.tap_cost}else{0.0}))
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
    let mut starts=0;
    let mut hits=0;
    let mut best=seed.filter(|s|self.valid(s)&&self.violations(s)==0).map(|s|(self.total(&s),s));
    let start=std::time::Instant::now();
    while starts<sa.max_starts {
      let seeds:Vec<_>=(0..sa.starts_per_batch.min(sa.max_starts-starts)).map(|_|fastrand::u64(..)).collect();
      let initial=if starts==0{seed}else{None};
      let results:Vec<Result<Option<(f64,State)>>>=seeds.par_iter().enumerate().map(|(i,&s)|{
        let mut rng=fastrand::Rng::with_seed(s);
        let st=if i==0 && initial.is_some(){initial.unwrap()}else{self.initial(&mut rng)?};
        Ok(self.anneal(st,&mut rng,config.symbols.steps))
      }).collect();
      for r in results {
        starts+=1;
        if let Some((c,s))=r? {
          match best {
            Some((b,_)) if c>b+1e-8=>{},
            Some((b,_)) if (c-b).abs()<=1e-8=>hits+=1,
            _=>{best=Some((c,s));hits=1;}
          }
        }
      }
      println!("[Layers] {starts} starts, best {:.3} x{hits} ({:.1}s)",best.map_or(f64::NAN,|b|b.0),start.elapsed().as_secs_f32());
      if crate::SHUTDOWN.load(std::sync::atomic::Ordering::Relaxed)||hits>=sa.stop_after_hits{break;}
    }
    best.map(|(_,s)|s).context("no valid layer layout found; increase search steps or check pair constraints")
  }

  fn report(&self,st:&State) {
    let mut effort=0.0;let mut taps=0.0;let mut sfb=0.0;let mut scissors=0.0;let mut roll=0.0;
    let mut tap_count=[0.0;3];
    for id in 0..KEYS {
      let p=st.loc[id];let f=self.g.uni[id];
      effort+=f*self.effort_cost(id,p);
      if layer(p)!=BASE{tap_count[layer(p)]+=f;taps+=f*self.tap_cost;}
    }
    for g in &self.g.grams{
      let [a,b,c]=g.keys.map(|id|st.loc[id as usize]);let i=phys(a)*N+phys(b);let w=g.weight;
      if g.len==2{
        if held(a,b){tap_count[layer(b)]-=w;taps-=w*self.tap_cost;}
        if tapped(a,b){sfb+=w*self.t.xsfs[i];scissors+=w*self.t.xssc[i];}
        else{sfb+=w*self.t.sfb[i];scissors+=w*self.t.sc[i];roll+=w*self.t.roll[i];}
      }else if !tapped(a,b)&&!tapped(b,c){
        let j=i*N+phys(c);sfb+=w*self.t.sfs[j];scissors+=w*self.t.ssc[j];roll+=w*self.t.roll3[j];
      }
    }
    println!("cost={:.3} effort={effort:.3} taps={taps:.3} sfb={sfb:.3} scissors={scissors:.3} rolling={:.3} (per 100 letters, movable-key events)",self.total(st),-roll);
    println!("layer taps: raise={:.2} lower={:.2}; pair alignment violations={}",tap_count[RAISE],tap_count[LOWER],self.violations(st));
  }
}

fn text(st:&State)->String {
  let mut out=String::new();
  for (l,name) in ["BASE","RAISE","LOWER"].iter().enumerate(){
    out.push_str(name);out.push('\n');
    for r in 0..3{
      let row:Vec<String>=(0..10).map(|c|{
        let p=l*N+r*10+c;let id=st.grid[p];
        if let Some(k)=arrow(p){k.into()}else if is_special(id){SPECIALS[(id-FIRST_SPECIAL) as usize].into()}else if id==EMPTY{"·".into()}else if id==SPACE{"␣".into()}else{keycorpus::key_char(id).to_string()}
      }).collect();
      out.push_str(&row.join(" "));out.push('\n');
    }
  }
  out
}
fn parse(s:&str)->Result<(Layout,State)> {
  let lines:Vec<_>=s.lines().filter(|l|!l.trim().is_empty()).collect();
  anyhow::ensure!(lines.len()==12,"expected BASE, RAISE, LOWER with three rows each");
  let mut grid=[EMPTY;ALL];let mut base_text=String::new();
  for (l,name) in ["BASE","RAISE","LOWER"].iter().enumerate() {
    anyhow::ensure!(lines[l*4].trim()==*name,"expected {name}");
    for r in 0..3{
      let keys:Vec<_>=lines[l*4+r+1].split_whitespace().collect();
      anyhow::ensure!(keys.len()==10,"expected ten slots per row");
      for (c,&token) in keys.iter().enumerate(){
        let p=l*N+r*10+c;
        if let Some(k)=arrow(p){anyhow::ensure!(token==k,"expected fixed arrow {k}");continue;}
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
  let p=Problem::new(base,&g,&t,config)?;
  let out=dir.join("layers.txt");
  // 이전 파일 이름은 해당 베이스와 새 제약에 맞는 경우에만 시작점으로 사용.
  let seed=[out.clone(), dir.join(format!("layers-{label}.txt"))].into_iter()
    .filter_map(|path|std::fs::read_to_string(path).ok().and_then(|s|parse(&s).ok()))
    .find(|(b,s)| b.slots==base.slots&&p.valid(s)&&p.violations(s)==0).map(|(_,s)|s);
  let st=p.search(config,seed)?;
  anyhow::ensure!(p.valid(&st)&&p.violations(&st)==0,"optimizer returned an invalid layout");
  let result=text(&st);
  let tmp=out.with_extension("txt.tmp");std::fs::write(&tmp,&result)?;std::fs::rename(&tmp,&out)?;
  print!("{result}");
  Ok(())
}
pub fn score_files(config:&Config,files:&[String],english:&CorpusStats,code:&CorpusStats,rare:u32)->Result<()> {
  anyhow::ensure!(!files.is_empty(),"usage: <result_path> layers-score <layers_file>...");
  let t=Tables::new(config);
  let g=Ngrams::new(english,code,config.code_share,rare,config.bigram_coverage,config.trigram_coverage);
  g.print_frequencies(rare,config.code_share);
  for f in files {
    let (base,st)=parse(&std::fs::read_to_string(f).with_context(||format!("reading {f}"))?)?;
    anyhow::ensure!(base.base_ok(rare),"{f}: base does not match current rare letters");
    let p=Problem::new(&base,&g,&t,config)?;
    anyhow::ensure!(p.valid(&st)&&p.violations(&st)==0,"{f}: placement or pair-rule violation");
    println!("[{f}]");print!("{}",text(&st));p.report(&st);
  } Ok(())
}

#[cfg(test)]
mod tests{
  use super::*;
  fn cfg()->Config{crate::config::load_config(Path::new(concat!(env!("CARGO_MANIFEST_DIR"),"/config.toml"))).unwrap()}
  #[test]
  fn shapes_cover_all_families_and_keep_arrows_and_special_groups() {
    let shapes=number_shapes();
    let slots=lower_slots();
    let blocks=special_rows();
    assert_eq!(blocks.len(),5);
    for (family,placements) in shapes.families.iter().enumerate() {
      assert!(!placements.is_empty());
      for p in placements {
        assert!(p.iter().all(|&loc|slots.contains(&loc)));
        let mut v=p.to_vec();v.sort_unstable();v.dedup();
        assert_eq!(v.len(),LOWER_GROUP_LEN);
        let control_row:[u8;4]=p[10..].try_into().unwrap();
        assert!(blocks.contains(&control_row));
        if family==0 {
          let mut core=p[1..10].to_vec();core.sort_unstable();
          let first=core[0];
          assert!(first==66||first==67);
          assert_eq!(core,(0..3).flat_map(|r|(0..3).map(move |c|first+r*10+c)).collect::<Vec<_>>());
        } else {
          let extra=if family==1{9}else{5};
          let row=phys(p[1])/10;
          assert_ne!(row,1); // left home arrows stay put
          for d in 1..=9 {
            assert_eq!(phys(p[d])/10==row,d!=extra);
          }
          assert_ne!(phys(p[0])/10,row);
        }
      }
    }
    // Top row inroll, 5 and 0 on the bottom row of opposite hands;
    // special keys may use the remaining full right-home hand row.
    let sample=[87,60,61,62,63,81,69,68,67,66,76,77,78,79];
    assert!(shapes.families[2].contains(&sample));
    // Both extras on the right, special row on the left bottom.
    let same_hand=[86,60,61,62,63,89,69,68,67,66,80,81,82,83];
    assert!(shapes.contains(&same_hand));
    // Bottom-row numeric core with both extras on top: special row can
    // move to the opposite hand home row.
    let bottom=[62,80,81,82,83,63,89,88,87,86,76,77,78,79];
    assert!(shapes.contains(&bottom));
    // 9/0 may be in different rows and on different hands.
    let split_rows=[76,60,61,62,63,66,67,68,69,80,86,87,88,89];
    assert!(shapes.families[1].contains(&split_rows));
    // 3×3 + zero on the opposite hand; controls above/below fixed arrows.
    let keypad=[63,66,67,68,76,77,78,86,87,88,80,81,82,83];
    assert!(shapes.families[0].contains(&keypad));
    // No numeric group may use the reserved arrows or inner columns.
    let mut bad=same_hand;bad[0]=70;assert!(!shapes.contains(&bad));
    let mut bad=same_hand;bad[0]=84;assert!(!shapes.contains(&bad));
    assert!(shapes.families.iter().flatten().any(|p|phys(p[0])/10==1));
    for row in &blocks {
      assert!(shapes.families.iter().flatten().any(|p|p[10..]==row[..]));
    }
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
  fn taps_only_on_entering_or_switching_nonbase_layers(){
    assert!(!tapped(0,1));assert!(tapped(0,30));assert!(!tapped(30,31));assert!(tapped(30,60));assert!(tapped(60,30));assert!(!tapped(60,0));
    assert!(held(30,31));assert!(!held(30,60));assert!(!held(0,1));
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
        assert_eq!(next.grid[..N].iter().filter(|&&id|is_symbol(id)).count(),5);
        assert_eq!(next.grid[N..2*N].iter().filter(|&&id|is_symbol(id)).count(),21);
        assert_eq!(next.grid[2*N..].iter().filter(|&&id|is_symbol(id)).count(),6);
        st=next;tested+=1;
      }
    }
    assert!(tested>100);
    let home=76u8;
    let top=66u8;
    let zero=FIRST_DIGIT as usize;
    assert!((p.effort_cost(zero,top)-t.eff[phys(top)]-p.zero_off_home_extra).abs()<1e-9);
    assert_eq!(p.effort_cost(zero,home),t.eff[phys(home)]);
  }
  #[test]
  fn search_outputs_a_shape_aligned_valid_layout() {
    let mut config=cfg();
    config.sa.starts_per_batch=2;
    config.sa.max_starts=8;
    config.sa.stop_after_hits=1;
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
