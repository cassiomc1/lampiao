//! `lampiao lipsync <voice.wav> --out <frames.jsonl>`: mouth shape keys from a voice recording and its text, written as
//! `set.<object>.morph` tracks in frames.jsonl (English and Portuguese).
//!
//! Three steps, all deterministic and dependency-free:
//! 1. **Audio** (`analyze`): the WAV is cut into 10 ms hops (25 ms windows). Per hop it measures loudness (dB RMS),
//!    zero-crossing rate (high for hissing consonants: s, sh, x, f) and the balance between a low band (< ~0.9 kHz)
//!    and a mid band (~0.9–3.5 kHz), which leans towards spread vowels (i, e) or rounded ones (o, u). An adaptive
//!    noise floor with hysteresis marks the stretches that hold speech (*islands*); gaps shorter than 120 ms (the
//!    closure of a p, t or k) are bridged, so the mouth only shuts in real pauses, breaths and at the ends.
//! 2. **Text** (`clauses`): the transcript becomes clauses (split at punctuation) of syllables, each with one or two
//!    mouth shapes from the five vowels A I U E O and an onset class (lips closed for m/b/p, lip on teeth for f/v,
//!    rounded for w). Portuguese follows Brazilian pronunciation (final unstressed e → i, o → u, nasal a-o → a+u,
//!    final l → u); English uses spelling rules (silent final e, vowel digraphs, r-colored vowels) plus a short word list.
//! 3. **Alignment** (`align`): when the text has as many clauses as the audio has islands, clause k fills island k;
//!    otherwise the syllables are spread over the voiced time in order, so no syllable ever lands in silence.
//!
//! Each frame then mixes the shapes around its time (neighbouring syllables cross-fade, which approximates
//! coarticulation), scales the opening by the loudness envelope, narrows it on hissing consonants and dips it at
//! bilabial onsets. Without text, the shapes come from the low/mid band balance alone; without audio (`--text`
//! only), syllables are timed at an average speaking rate, for previs before the voice exists.
//!
//! Output keys (`--names`): `autorig` (default: `jaw_open` and `viseme_aa|ih|ou|ee|oh`, the keys auto-rig's facial
//! rig creates; `blink_l`/`blink_r`), `vrm` (`aa ih ou ee oh`, `blinkLeft`/`blinkRight`, no jaw key) or `jaw`
//! (only `jaw_open`). `--map aa=Mouth_A,jaw=-` renames or (with `-`) drops single keys. `--blink` adds seeded
//! natural blinks over the clip, and `--expr mouth_smile=0.4` holds an expression with soft ease in and out.
//!
//! Timing: frame `first` (1) is video time 0, so a clip with `start` S lines up with an audio track whose `start`
//! is S. `--spec lines.json` takes several clips (several lines or characters) in one call.

use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

// ───────────────────────────── shapes ─────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vis {
    A,
    I,
    U,
    E,
    O,
}

impl Vis {
    const ALL: [Vis; 5] = [Vis::A, Vis::I, Vis::U, Vis::E, Vis::O];
    fn idx(self) -> usize {
        self as usize
    }
    /// how far the jaw opens for this vowel, 0..1
    fn jaw(self) -> f32 {
        match self {
            Vis::A => 1.0,
            Vis::E => 0.55,
            Vis::O => 0.7,
            Vis::I => 0.3,
            Vis::U => 0.35,
        }
    }
    fn key(self) -> &'static str {
        match self {
            Vis::A => "aa",
            Vis::I => "ih",
            Vis::U => "ou",
            Vis::E => "ee",
            Vis::O => "oh",
        }
    }
    fn letter(self) -> &'static str {
        match self {
            Vis::A => "A",
            Vis::I => "I",
            Vis::U => "U",
            Vis::E => "E",
            Vis::O => "O",
        }
    }
}

/// How a syllable starts, as far as the lips are concerned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Onset {
    Open,
    /// m, b, p: lips closed
    Bilabial,
    /// f, v: lower lip on the teeth, mouth nearly closed
    Labiodental,
    /// w (and "qu"/"gu" glides): lips rounded briefly
    Round,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Syl {
    /// one or two shapes with their share of the syllable
    pub vis: Vec<(Vis, f32)>,
    pub onset: Onset,
    /// relative length (1 = an ordinary syllable)
    pub weight: f32,
}

fn syl(vis: &[(Vis, f32)], onset: Onset, weight: f32) -> Syl {
    Syl { vis: vis.to_vec(), onset, weight }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lang {
    Pt,
    En,
}

impl Lang {
    pub fn parse(s: &str) -> Result<Option<Lang>> {
        Ok(match s {
            "auto" => None,
            "pt" | "pt-br" | "pt_BR" | "pt-BR" | "por" => Some(Lang::Pt),
            "en" | "en-us" | "en-US" | "en_US" | "en-gb" | "eng" => Some(Lang::En),
            _ => bail!("lipsync: unknown --lang \"{s}\" (auto, pt, en)"),
        })
    }
    fn name(self) -> &'static str {
        match self {
            Lang::Pt => "pt",
            Lang::En => "en",
        }
    }
}

/// Guesses the language of a transcript from Portuguese letters and common short words of each language.
pub fn detect_lang(text: &str) -> Lang {
    let lower = text.to_lowercase();
    let mut pt = lower.chars().filter(|c| "\u{e3}\u{f5}\u{e7}\u{e1}\u{e9}\u{ed}\u{f3}\u{fa}\u{e2}\u{ea}\u{f4}".contains(*c)).count() as i32 * 2;
    let mut en = 0i32;
    // no word that is also common English (do, no, as, um, me, a)
    const PT_WORDS: &[&str] = &[ // pt-ok
        "de", "que", "e", "uma", "para", "com", "os", "da", "na", "em", "eu", "voce", "nao", "isso", "mas", "tem", "muito", // pt-ok
        "oi", "ola", "tudo", "bem", "bom", "boa", "dia", "noite", "sim", "obrigado", "obrigada", "sou", "estou", "esta", "vamos", // pt-ok
        "aqui", "agora", "hoje", "ele", "ela", "meu", "minha", "vai", "ja", "gente", "tchau", "pois", "nos", "dos", "das", "pra", // pt-ok
    ];
    const EN_WORDS: &[&str] = &[
        "the", "and", "is", "you", "to", "of", "that", "it", "in", "with", "for", "this", "are", "was", "what", "i", "my", "we",
        "be", "have", "no", "do", "not", "know", "hi", "hello", "yes", "yeah", "okay", "good", "morning", "thanks", "thank",
        "please", "how", "can", "will", "don", "don't", "i'm", "it's", "let's", "there", "here", "your", "me", "so",
    ];
    let lower = lower.replace('\u{2019}', "'");
    for w in lower.split(|c: char| !c.is_alphabetic() && c != '\'').map(|w| w.trim_matches('\'')).filter(|w| !w.is_empty()) {
        let plain = fold(w);
        if PT_WORDS.contains(&plain.as_str()) {
            pt += 1;
        }
        if EN_WORDS.contains(&w) {
            en += 1;
        }
    }
    if pt > en { Lang::Pt } else { Lang::En }
}

/// Lowercase ASCII fold of accented Latin letters (for word lists).
fn fold(w: &str) -> String {
    w.chars()
        .map(|c| match c {
            '\u{e1}' | '\u{e0}' | '\u{e2}' | '\u{e3}' => 'a',
            '\u{e9}' | '\u{ea}' => 'e',
            '\u{ed}' => 'i',
            '\u{f3}' | '\u{f4}' | '\u{f5}' => 'o',
            '\u{fa}' | '\u{fc}' => 'u',
            '\u{e7}' => 'c',
            c => c,
        })
        .collect()
}

// ───────────────────────────── text → syllables ─────────────────────────────

/// Splits a transcript into clauses (at . ! ? ; : , … — and line breaks) of syllables.
pub fn clauses(text: &str, lang: Lang) -> Vec<Vec<Syl>> {
    let mut out: Vec<Vec<Syl>> = Vec::new();
    let mut cur: Vec<Syl> = Vec::new();
    let mut word = String::new();
    let flush_word = |word: &mut String, cur: &mut Vec<Syl>| {
        if !word.is_empty() {
            cur.extend(match lang {
                Lang::Pt => pt_word(word),
                Lang::En => en_word(word),
            });
            word.clear();
        }
    };
    for ch in text.chars() {
        if ch.is_alphabetic() {
            word.extend(ch.to_lowercase());
        } else if (ch == '\'' || ch == '\u{2019}') && !word.is_empty() {
            word.push('\''); // contractions: "I'm", "don't"
        } else if ch.is_ascii_digit() {
            flush_word(&mut word, &mut cur);
            let w = digit_word(ch, lang);
            word.push_str(w);
            flush_word(&mut word, &mut cur);
        } else {
            flush_word(&mut word, &mut cur);
            if ".!?;:,\n\u{2026}\u{2014}()\"".contains(ch) && !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        }
    }
    flush_word(&mut word, &mut cur);
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// The transcript's words in order, each with its number of syllables (the same split as `clauses`, so word k
/// starts at the sum of the counts before it in the flattened syllables).
pub fn word_list(text: &str, lang: Lang) -> Vec<(String, usize)> {
    let mut out = Vec::new();
    let mut word = String::new();
    let count = |w: &str| match lang {
        Lang::Pt => pt_word(w).len(),
        Lang::En => en_word(w).len(),
    };
    for ch in text.chars() {
        if ch.is_alphabetic() {
            word.extend(ch.to_lowercase());
        } else if (ch == '\'' || ch == '\u{2019}') && !word.is_empty() {
            word.push('\'');
        } else {
            if !word.is_empty() {
                let n = count(&word);
                out.push((std::mem::take(&mut word), n));
            }
            if ch.is_ascii_digit() {
                let w = digit_word(ch, lang);
                out.push((w.to_string(), count(w)));
            }
        }
    }
    if !word.is_empty() {
        let n = count(&word);
        out.push((word, n));
    }
    out
}

/// A marker id for a word: `w<n>_<letters>` in plain ASCII (accents folded, other characters dropped).
pub fn word_id(n: usize, w: &str) -> String {
    let core: String = fold(w).chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    format!("w{n}_{core}")
}

fn digit_word(d: char, lang: Lang) -> &'static str {
    let i = d.to_digit(10).unwrap_or(0) as usize;
    match lang {
        Lang::Pt => ["zero", "um", "dois", "tr\u{ea}s", "quatro", "cinco", "seis", "sete", "oito", "nove"][i],
        Lang::En => ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"][i],
    }
}

fn is_vowel_pt(c: char) -> bool {
    matches!(fold(&c.to_string()).chars().next().unwrap_or(c), 'a' | 'e' | 'i' | 'o' | 'u' | 'y')
}

fn base_vis(c: char) -> Vis {
    match fold(&c.to_string()).chars().next().unwrap_or(c) {
        'a' => Vis::A,
        'e' => Vis::E,
        'i' | 'y' => Vis::I,
        'o' => Vis::O,
        _ => Vis::U,
    }
}

fn accented(c: char) -> bool {
    "\u{e1}\u{e0}\u{e2}\u{e9}\u{ea}\u{ed}\u{f3}\u{f4}\u{fa}".contains(c)
}

fn onset_of(cluster: &[char]) -> Onset {
    if cluster.iter().any(|c| matches!(c, 'm' | 'b' | 'p')) {
        Onset::Bilabial
    } else if cluster.iter().any(|c| matches!(c, 'f' | 'v')) {
        Onset::Labiodental
    } else if cluster.contains(&'w') {
        Onset::Round
    } else {
        Onset::Open
    }
}

/// The consonants of `cons` (between two vowel groups) that start the next syllable.
fn onset_split(cons: &[char], word_start: bool) -> &[char] {
    if word_start || cons.len() <= 1 {
        return cons;
    }
    let n = cons.len();
    let last2: String = cons[n - 2..].iter().collect();
    const PAIRS: &[&str] = &["lh", "nh", "ch", "sh", "th", "ph", "wh", "gh", "pr", "br", "tr", "dr", "cr", "gr", "fr", "vr", "pl", "bl", "cl", "gl", "fl", "qu"];
    if PAIRS.contains(&last2.as_str()) {
        &cons[n - 2..]
    } else {
        &cons[n - 1..]
    }
}

/// Portuguese (Brazilian) word → syllables.
pub fn pt_word(w: &str) -> Vec<Syl> {
    let w: String = w.chars().filter(|c| *c != '\'').collect();
    let w = w.as_str();
    if w == "\u{e9}" {
        return vec![syl(&[(Vis::E, 1.0)], Onset::Open, 1.0)]; // the verb "is", not the conjunction
    }
    let plain = fold(w);
    // short function words whose vowel reduces
    match plain.as_str() {
        "de" | "que" | "se" | "me" | "te" | "lhe" | "e" => {
            let on = onset_of(&w.chars().take_while(|c| !is_vowel_pt(*c)).collect::<Vec<_>>());
            return vec![syl(&[(Vis::I, 1.0)], on, 0.7)];
        }
        "o" | "os" | "do" | "dos" | "no" | "nos" | "lo" | "los" => {
            let on = onset_of(&w.chars().take_while(|c| !is_vowel_pt(*c)).collect::<Vec<_>>());
            return vec![syl(&[(Vis::U, 1.0)], on, 0.7)];
        }
        _ => {}
    }
    let mut cs: Vec<char> = w.chars().collect();
    // "qu"/"gu" before e/i: the u is silent ("que", "guerra"); before a/o it is a glide ("quatro"): drop it and round
    let mut glide_at: Vec<usize> = Vec::new();
    let mut i = 0;
    while i + 1 < cs.len() {
        if (cs[i] == 'q' || cs[i] == 'g') && cs[i + 1] == 'u' && i + 2 < cs.len() && is_vowel_pt(cs[i + 2]) {
            let next = fold(&cs[i + 2].to_string());
            if next != "e" && next != "i" {
                glide_at.push(i);
            }
            cs.remove(i + 1);
        }
        i += 1;
    }
    // vowel groups with the consonants before them
    let mut groups: Vec<(Vec<char>, Vec<char>, usize)> = Vec::new(); // (consonants before, vowels, index of first vowel)
    let mut cons: Vec<char> = Vec::new();
    let mut k = 0;
    while k < cs.len() {
        if is_vowel_pt(cs[k]) {
            let start = k;
            let mut v = Vec::new();
            while k < cs.len() && is_vowel_pt(cs[k]) {
                v.push(cs[k]);
                k += 1;
            }
            groups.push((std::mem::take(&mut cons), v, start));
        } else {
            cons.push(cs[k]);
            k += 1;
        }
    }
    let coda = cons; // consonants after the last vowel
    let mut out: Vec<Syl> = Vec::new();
    let ng = groups.len();
    for (gi, (before, vowels, start)) in groups.iter().enumerate() {
        let mut on = onset_of(onset_split(before, gi == 0));
        if glide_at.iter().any(|&g| g + 1 == *start) {
            on = Onset::Round;
        }
        let last_group = gi + 1 == ng;
        let mut j = 0;
        let mut first = true;
        while j < vowels.len() {
            let a = vowels[j];
            let b = vowels.get(j + 1).copied();
            let this_on = if first { on } else { Onset::Open };
            first = false;
            let pair = b.map(|b| fold(&format!("{a}{b}")));
            let nasal_pair = b.is_some() && (a == '\u{e3}' || a == '\u{f5}');
            let di: Option<&[(Vis, f32)]> = match pair.as_deref() {
                Some("ou") => Some(&[(Vis::O, 1.0)]),
                Some("ei") => Some(&[(Vis::E, 0.7), (Vis::I, 0.3)]),
                Some("ai") => Some(&[(Vis::A, 0.65), (Vis::I, 0.35)]),
                Some("oi") => Some(&[(Vis::O, 0.65), (Vis::I, 0.35)]),
                Some("ui") => Some(&[(Vis::U, 0.6), (Vis::I, 0.4)]),
                Some("au") => Some(&[(Vis::A, 0.65), (Vis::U, 0.35)]),
                Some("eu") => Some(&[(Vis::E, 0.65), (Vis::U, 0.35)]),
                Some("iu") => Some(&[(Vis::I, 0.6), (Vis::U, 0.4)]),
                Some("ao") if nasal_pair => Some(&[(Vis::A, 0.6), (Vis::U, 0.4)]),
                Some("ae") if nasal_pair => Some(&[(Vis::A, 0.6), (Vis::I, 0.4)]),
                Some("oe") if nasal_pair => Some(&[(Vis::O, 0.6), (Vis::I, 0.4)]),
                _ => None,
            };
            if let Some(d) = di {
                out.push(syl(d, this_on, 1.15));
                j += 2;
                continue;
            }
            let at_end = last_group && j + 1 == vowels.len();
            let v = base_vis(a);
            let s = if at_end && ng > 1 && !accented(a) && (coda.is_empty() || coda == ['s']) && v == Vis::E {
                syl(&[(Vis::I, 1.0)], this_on, 0.7) // "leite" → leit[i]
            } else if at_end && ng > 1 && !accented(a) && (coda.is_empty() || coda == ['s']) && v == Vis::O {
                syl(&[(Vis::U, 1.0)], this_on, 0.7) // "gato" → gat[u]
            } else if at_end && (coda == ['m'] || coda == ['n', 's'] || coda == ['m', 's']) && v == Vis::A {
                syl(&[(Vis::A, 0.6), (Vis::U, 0.4)], this_on, 1.1) // "falam" → fal[ãu] pt-ok
            } else if at_end && (coda == ['m'] || coda == ['n', 's'] || coda == ['m', 's']) && v == Vis::E {
                syl(&[(Vis::E, 0.6), (Vis::I, 0.4)], this_on, 1.1) // "tem" → t[ẽi]
            } else if at_end && coda == ['l'] {
                syl(&[(v, 0.7), (Vis::U, 0.3)], this_on, 1.1) // "Brasil" → brasi[u]
            } else if at_end && v == Vis::A && ng > 1 && !accented(a) && coda.is_empty() {
                syl(&[(Vis::A, 1.0)], this_on, 0.8)
            } else {
                syl(&[(v, 1.0)], this_on, if accented(a) { 1.2 } else { 1.0 })
            };
            out.push(s);
            j += 1;
        }
    }
    out
}

/// English word → syllables (spelling rules; American vowels).
pub fn en_word(w: &str) -> Vec<Syl> {
    use Vis::*;
    let one = |v: &[(Vis, f32)], on: Onset, wt: f32| vec![syl(v, on, wt)];
    let w = w.trim_matches('\'');
    if w.contains('\'') {
        // contractions: a few common ones whole, else the base word (+ a reduced syllable for "n't")
        match w {
            "i'm" | "i'll" | "i'd" | "i've" => return one(&[(A, 0.6), (I, 0.4)], Onset::Open, 1.1),
            "don't" => return one(&[(O, 0.65), (U, 0.35)], Onset::Open, 1.1),
            "won't" => return one(&[(O, 0.65), (U, 0.35)], Onset::Round, 1.1),
            "can't" | "aren't" => return one(&[(A, 1.0)], Onset::Open, 1.0),
            "you're" | "you'll" => return one(&[(U, 1.0)], Onset::Open, 1.0),
            "we're" | "we'll" | "we've" => return one(&[(I, 1.0)], Onset::Round, 1.0),
            "they're" | "they'll" => return one(&[(E, 0.65), (I, 0.35)], Onset::Open, 1.1),
            _ => {}
        }
        if let Some(base) = w.strip_suffix("n't") {
            let mut v = en_word(base);
            v.push(syl(&[(A, 1.0)], Onset::Open, 0.5));
            return v;
        }
        let base = w.split('\'').next().unwrap_or(w);
        return en_word(base);
    }
    let w: String = w.chars().filter(|c| c.is_ascii_alphabetic()).collect();
    if w.is_empty() {
        return Vec::new();
    }
    // frequent words whose spelling misleads the rules
    let short: Option<Vec<Syl>> = match w.as_str() {
        "a" | "the" => Some(one(&[(A, 1.0)], Onset::Open, 0.6)),
        "i" | "eye" | "aye" => Some(one(&[(A, 0.6), (I, 0.4)], Onset::Open, 1.1)),
        "to" | "too" | "two" | "do" | "who" | "you" | "through" => Some(one(&[(U, 1.0)], if w == "two" { Onset::Round } else { Onset::Open }, 0.9)),
        "of" => Some(one(&[(A, 1.0)], Onset::Open, 0.6)),
        "one" | "won" => Some(one(&[(A, 1.0)], Onset::Round, 1.0)),
        "once" => Some(one(&[(A, 1.0)], Onset::Round, 1.0)),
        "are" => Some(one(&[(A, 1.0)], Onset::Open, 0.9)),
        "was" | "what" => Some(one(&[(A, 1.0)], Onset::Round, 0.9)),
        "were" => Some(one(&[(E, 1.0)], Onset::Round, 0.9)),
        "your" | "four" | "for" | "or" | "more" | "door" => Some(one(&[(O, 1.0)], onset_of(&w.chars().take(1).collect::<Vec<_>>()), 1.0)),
        "said" | "says" => Some(one(&[(E, 1.0)], Onset::Open, 1.0)),
        "have" | "has" | "had" => Some(one(&[(A, 1.0)], Onset::Open, 0.9)),
        "give" | "live" | "gives" => Some(one(&[(I, 1.0)], Onset::Open, 0.9)),
        "love" | "come" | "some" | "done" | "none" | "does" | "from" => Some(one(&[(A, 1.0)], onset_of(&w.chars().take(2).collect::<Vec<_>>()), 1.0)),
        "people" => Some(vec![syl(&[(I, 1.0)], Onset::Bilabial, 1.0), syl(&[(A, 1.0)], Onset::Bilabial, 0.6)]),
        "know" | "show" | "low" | "slow" | "grow" | "own" | "snow" | "blow" | "throw" | "bowl" | "though" | "so" | "go" | "no" | "oh" => {
            Some(one(&[(O, 0.65), (U, 0.35)], onset_of(&w.chars().take_while(|c| !"aeiou".contains(*c)).collect::<Vec<_>>()), 1.1))
        }
        _ => None,
    };
    if let Some(s) = short {
        return s;
    }
    let mut cs: Vec<char> = w.chars().collect();
    let n0 = cs.len();
    // silent endings: -ed (not after t/d), -es (not after a hissing sound), final e
    let mut long_before_e = false;
    let mut le_syllable = false;
    let is_v = |c: char| "aeiou".contains(c);
    let vowel_count = cs.iter().filter(|c| is_v(**c)).count();
    if n0 > 3 && cs.ends_with(&['e', 'd']) && !matches!(cs[n0 - 3], 't' | 'd') && vowel_count > 1 {
        cs.remove(n0 - 2);
    } else if n0 > 3 && cs.ends_with(&['e', 's']) && !matches!(cs[n0 - 3], 's' | 'x' | 'z' | 'h' | 'g' | 'c') && vowel_count > 1 {
        cs.remove(n0 - 2);
        long_before_e = n0 >= 4 && !is_v(cs[n0 - 3]) && is_v(cs[n0 - 4]);
    } else if n0 > 2 && cs[n0 - 1] == 'e' && !is_v(cs[n0 - 2]) && vowel_count > 1 {
        cs.pop();
        if cs[n0 - 2] == 'l' && n0 > 3 && !is_v(cs[n0 - 3]) {
            // "table", "little": the -le is its own reduced syllable (added below); one consonant before it keeps
            // the vowel long ("table"), two make it short ("little")
            le_syllable = true;
            long_before_e = n0 >= 5 && is_v(cs[n0 - 4]) && (n0 < 6 || !is_v(cs[n0 - 5])) && cs[n0 - 3] != cs[n0 - 4];
        } else {
            long_before_e = n0 >= 3 && is_v(cs[n0 - 3]) && (n0 < 4 || !is_v(cs[n0 - 4]));
        }
    }
    let n = cs.len();
    // y is a vowel unless it starts the word or comes before a vowel; w is part of a vowel after one
    let vowel_at = |i: usize| -> bool {
        let c = cs[i];
        if is_v(c) {
            return true;
        }
        if c == 'y' {
            return i > 0 && !(i + 1 < n && is_v(cs[i + 1]));
        }
        if c == 'w' {
            return i > 0 && is_v(cs[i - 1]) && !(i + 1 < n && is_v(cs[i + 1]));
        }
        false
    };
    let mut groups: Vec<(Vec<char>, String, usize)> = Vec::new(); // consonants before, vowel letters, end index
    let mut cons: Vec<char> = Vec::new();
    let mut i = 0;
    while i < n {
        if vowel_at(i) {
            let mut v = String::new();
            while i < n && vowel_at(i) {
                v.push(cs[i]);
                i += 1;
            }
            groups.push((std::mem::take(&mut cons), v, i));
        } else {
            cons.push(cs[i]);
            i += 1;
        }
    }
    let mut out: Vec<Syl> = Vec::new();
    let ng = groups.len();
    for (gi, (before, v, end)) in groups.iter().enumerate() {
        let on = onset_of(onset_split(before, gi == 0));
        let next = |k: usize| cs.get(end + k).copied();
        let last = gi + 1 == ng;
        let r_after = next(0) == Some('r') && !next(1).is_some_and(is_v);
        let gh_after = next(0) == Some('g') && next(1) == Some('h');
        // a single vowel letter is long with a silent e after one consonant, or open at the end of a word
        let single_long = v.len() == 1 && ((last && long_before_e) || (last && *end == n && (ng == 1 || v == "o")));
        let shapes: Vec<(Vis, f32)> = match v.as_str() {
            "ee" | "ea" | "ie" | "ey" => vec![(I, 1.0)],
            "ei" | "ai" | "ay" | "eigh" => vec![(E, 0.65), (I, 0.35)],
            "oo" | "ew" | "ue" | "ui" | "ou" if v == "ou" && next(0) == Some('g') && next(1) == Some('h') => vec![(O, 1.0)],
            "oo" | "ew" | "ue" | "ui" => vec![(U, 1.0)],
            "ou" | "ow" => vec![(A, 0.6), (U, 0.4)],
            "oa" | "oe" => vec![(O, 0.65), (U, 0.35)],
            "oi" | "oy" => vec![(O, 0.6), (I, 0.4)],
            "au" | "aw" => vec![(O, 1.0)],
            "y" if ng == 1 => vec![(A, 0.6), (I, 0.4)],
            "y" => vec![(I, 1.0)],
            "i" if gh_after => vec![(A, 0.6), (I, 0.4)],
            "a" if r_after => vec![(A, 1.0)],
            "o" if r_after => vec![(O, 1.0)],
            "e" | "i" | "u" if r_after => vec![(E, 1.0)],
            "a" if single_long => vec![(E, 0.65), (I, 0.35)],
            "e" if single_long => vec![(I, 1.0)],
            "i" if single_long => vec![(A, 0.6), (I, 0.4)],
            "o" if single_long => vec![(O, 0.65), (U, 0.35)],
            "u" if single_long => vec![(U, 1.0)],
            "a" => vec![(A, 1.0)],
            "e" => vec![(E, 1.0)],
            "i" => vec![(I, 1.0)],
            "o" => vec![(A, 1.0)], // American short o ("hot", "stop") opens like a
            "u" if matches!(before.last(), Some('p' | 'b' | 'f')) && matches!(next(0), Some('l' | 's' | 't')) => vec![(U, 1.0)], // "put", "full"
            "u" => vec![(A, 1.0)],
            other => {
                // longer clusters (hiatus): one syllable per vowel letter
                for (k, c) in other.chars().enumerate() {
                    let o = if k == 0 { on } else { Onset::Open };
                    let vis = match c {
                        'a' => A,
                        'e' => E,
                        'i' | 'y' => I,
                        'o' => O,
                        'w' => U,
                        _ => U,
                    };
                    out.push(syl(&[(vis, 1.0)], o, 0.8));
                }
                continue;
            }
        };
        let wt = if shapes.len() > 1 { 1.15 } else { 1.0 };
        out.push(syl(&shapes, on, wt));
    }
    if le_syllable {
        out.push(syl(&[(A, 1.0)], Onset::Open, 0.5));
    }
    if out.is_empty() {
        // no vowel letter at all ("hmm", "shh"): a closed hum
        out.push(syl(&[(U, 1.0)], onset_of(&cs), 0.6));
    }
    out
}

// ───────────────────────────── audio ─────────────────────────────

/// Reads a WAV file (PCM 8/16/24/32-bit or 32-bit float, any channel count) as mono samples.
pub fn read_wav_mono(path: &Path) -> Result<(u32, Vec<f32>)> {
    let b = std::fs::read(path).with_context(|| path.display().to_string())?;
    ensure!(b.len() >= 12 && &b[0..4] == b"RIFF" && &b[8..12] == b"WAVE", "not a WAV file: {} (convert it with ffmpeg -i in.mp3 out.wav)", path.display());
    let mut off = 12usize;
    let (mut fmt, mut ch, mut sr, mut bits) = (0u16, 1usize, 0u32, 16u16);
    let mut data: Option<&[u8]> = None;
    while off + 8 <= b.len() {
        let id = &b[off..off + 4];
        let sz = u32::from_le_bytes(b[off + 4..off + 8].try_into().unwrap()) as usize;
        off += 8;
        let end = (off + sz).min(b.len());
        if id == b"fmt " && sz >= 16 {
            fmt = u16::from_le_bytes([b[off], b[off + 1]]);
            ch = u16::from_le_bytes([b[off + 2], b[off + 3]]).max(1) as usize;
            sr = u32::from_le_bytes(b[off + 4..off + 8].try_into().unwrap());
            bits = u16::from_le_bytes([b[off + 14], b[off + 15]]);
            if fmt == 0xFFFE && sz >= 26 {
                fmt = u16::from_le_bytes([b[off + 24], b[off + 25]]); // WAVE_FORMAT_EXTENSIBLE: the sub-format GUID starts with the format
            }
        } else if id == b"data" {
            data = Some(&b[off..end]);
        }
        off += sz + (sz % 2);
    }
    let data = data.with_context(|| format!("{}: no data chunk", path.display()))?;
    ensure!(sr >= 4000, "{}: no usable fmt chunk", path.display());
    let bps = (bits as usize).div_ceil(8);
    let sample = |s: &[u8]| -> Option<f32> {
        Some(match (fmt, bits) {
            (1, 8) => (s[0] as f32 - 128.0) / 128.0,
            (1, 16) => i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0,
            (1, 24) => (i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) as f32 / 8_388_608.0,
            (1, 32) => i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f32 / 2_147_483_648.0,
            (3, 32) => f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
            _ => return None,
        })
    };
    ensure!(sample(&vec![0u8; bps.max(1)]).is_some(), "{}: unsupported WAV encoding (format {fmt}, {bits}-bit)", path.display());
    let frame = bps * ch;
    let mono = data
        .chunks_exact(frame)
        .map(|f| f.chunks_exact(bps).map(|s| sample(s).unwrap_or(0.0)).sum::<f32>() / ch as f32)
        .collect();
    Ok((sr, mono))
}

/// Per-hop measurements of a recording.
#[derive(Clone, Debug)]
pub struct Analysis {
    /// seconds per hop
    pub hop: f32,
    pub dur: f32,
    /// opening drive 0..1 (0 outside islands)
    pub energy: Vec<f32>,
    /// hissing consonant 0..1
    pub sib: Vec<f32>,
    /// spread (+1, towards i/e) vs rounded (−1, towards o/u), relative to the speaker's median
    pub bias: Vec<f32>,
    /// stretches that hold speech, in seconds
    pub islands: Vec<(f32, f32)>,
}

impl Analysis {
    fn at(v: &[f32], hop: f32, t: f32) -> f32 {
        if v.is_empty() || t < 0.0 {
            return 0.0;
        }
        let x = t / hop;
        let i = x.floor() as usize;
        if i + 1 >= v.len() {
            return if i < v.len() { v[i] } else { 0.0 };
        }
        let f = x - i as f32;
        v[i] * (1.0 - f) + v[i + 1] * f
    }
    pub fn energy_at(&self, t: f32) -> f32 {
        Self::at(&self.energy, self.hop, t)
    }
    pub fn sib_at(&self, t: f32) -> f32 {
        Self::at(&self.sib, self.hop, t)
    }
    pub fn bias_at(&self, t: f32) -> f32 {
        Self::at(&self.bias, self.hop, t)
    }
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn percentile(v: &[f32], p: f32) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s[((p * (s.len() - 1) as f32).round() as usize).min(s.len() - 1)]
}

/// Measures loudness, hiss and vowel colour every 10 ms and finds the speech islands.
pub fn analyze(sr: u32, x: &[f32]) -> Analysis {
    let hop_s = 0.01f32;
    let hop = ((sr as f32 * hop_s).round() as usize).max(1);
    let win = ((sr as f32 * 0.025).round() as usize).max(hop);
    let dur = x.len() as f32 / sr as f32;
    let nf = x.len().div_ceil(hop).max(1);
    // one-pole low-passes split the signal into a low (< ~0.9 kHz) and a mid (~0.9–3.5 kHz) band
    let lp = |fc: f32| {
        let a = (-2.0 * std::f32::consts::PI * fc / sr as f32).exp();
        let mut y = 0.0f32;
        x.iter().map(|&s| { y = a * y + (1.0 - a) * s; y }).collect::<Vec<f32>>()
    };
    let low = lp(900.0);
    let lp2 = lp(3500.0);
    let mut db = vec![0f32; nf];
    let mut zcr_hz = vec![0f32; nf];
    let mut raw_bias = vec![0f32; nf];
    for f in 0..nf {
        let c = f * hop;
        let a = c.saturating_sub(win / 2);
        let b = (a + win).min(x.len());
        if b <= a {
            db[f] = -120.0;
            continue;
        }
        let seg = &x[a..b];
        let rms = (seg.iter().map(|s| s * s).sum::<f32>() / seg.len() as f32).sqrt();
        db[f] = (20.0 * (rms + 1e-9).log10()).max(-120.0);
        let crossings = seg.windows(2).filter(|w| (w[0] >= 0.0) != (w[1] >= 0.0)).count();
        zcr_hz[f] = crossings as f32 / (2.0 * seg.len() as f32 / sr as f32);
        let el: f32 = low[a..b].iter().map(|s| s * s).sum();
        let em: f32 = lp2[a..b].iter().zip(&low[a..b]).map(|(h, l)| (h - l) * (h - l)).sum();
        raw_bias[f] = (em - el) / (em + el + 1e-12);
    }
    let peak = percentile(&db, 0.98);
    let floor = percentile(&db, 0.10).max(peak - 60.0);
    let range = (peak - floor).max(0.0);
    let mut voiced = vec![false; nf];
    if range >= 6.0 {
        let on = floor + (0.35 * range).max(6.0);
        let off = floor + (0.22 * range).max(3.0);
        let mut state = false;
        for f in 0..nf {
            state = if state { db[f] > off } else { db[f] > on };
            voiced[f] = state;
        }
    }
    // islands: voiced runs, short gaps bridged, blips dropped, edges padded
    let mut isl: Vec<(usize, usize)> = Vec::new();
    let mut f = 0;
    while f < nf {
        if voiced[f] {
            let s = f;
            while f < nf && voiced[f] {
                f += 1;
            }
            isl.push((s, f));
        } else {
            f += 1;
        }
    }
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for r in isl {
        match merged.last_mut() {
            Some(last) if (r.0 - last.1) as f32 * hop_s < 0.12 => last.1 = r.1,
            _ => merged.push(r),
        }
    }
    merged.retain(|r| (r.1 - r.0) as f32 * hop_s >= 0.05);
    let pad = 2usize;
    let merged: Vec<(usize, usize)> = merged.iter().map(|&(a, b)| (a.saturating_sub(pad), (b + pad).min(nf))).collect();
    let mut inside = vec![false; nf];
    for &(a, b) in &merged {
        inside[a..b].iter_mut().for_each(|v| *v = true);
    }
    // opening drive: level above the off threshold, eased (fast attack, slower release), zero outside islands
    let off_db = floor + (0.22 * range).max(3.0);
    let mut energy = vec![0f32; nf];
    let mut y = 0f32;
    for f in 0..nf {
        let target = if inside[f] && range >= 6.0 { ((db[f] - off_db) / (peak - off_db).max(1.0)).clamp(0.0, 1.0).powf(0.7) } else { 0.0 };
        let k = if target > y { (-hop_s / 0.015).exp() } else { (-hop_s / 0.05).exp() };
        y = k * y + (1.0 - k) * target;
        energy[f] = if inside[f] { y } else { 0.0 };
    }
    // keep the mouth from flapping shut inside an island: a floor while speaking
    for &(a, b) in &merged {
        for e in &mut energy[a..b] {
            *e = e.max(0.12);
        }
        // and ease in/out at the island edges
        for k in 0..3usize.min(b - a) {
            let g = (k + 1) as f32 / 4.0;
            energy[a + k] *= g;
            energy[b - 1 - k] *= g;
        }
    }
    let sib: Vec<f32> = (0..nf).map(|f| if inside[f] { smoothstep(2200.0, 4500.0, zcr_hz[f]) } else { 0.0 }).collect();
    let voiced_bias: Vec<f32> = (0..nf).filter(|&f| inside[f] && sib[f] < 0.5).map(|f| raw_bias[f]).collect();
    let med = percentile(&voiced_bias, 0.5);
    let spread = (percentile(&voiced_bias, 0.9) - percentile(&voiced_bias, 0.1)).max(0.05);
    let bias = (0..nf).map(|f| if inside[f] { ((raw_bias[f] - med) / (0.5 * spread)).clamp(-1.0, 1.0) } else { 0.0 }).collect();
    let islands = merged.iter().map(|&(a, b)| (a as f32 * hop_s, (b as f32 * hop_s).min(dur))).collect();
    Analysis { hop: hop_s, dur, energy, sib, bias, islands }
}

// ───────────────────────────── alignment ─────────────────────────────

#[derive(Clone, Debug, PartialEq)]
pub struct Seg {
    pub t0: f32,
    pub t1: f32,
    /// index into the flattened syllables
    pub syl: usize,
    /// this piece starts its syllable (a syllable split across two islands has a second piece)
    pub head: bool,
}

/// Places the syllables of each word from its known start: a word lasts until the next word starts, the end of
/// the speech island it starts in, or a ceiling of 0.35 s per syllable + 0.1 s, whichever comes first, so the
/// mouth closes in a pause instead of stretching a word across it. `counts` is the syllables per word.
pub fn align_words(syls: &[Syl], counts: &[usize], starts: &[f32], islands: &[(f32, f32)]) -> Vec<Seg> {
    let mut segs = Vec::new();
    let mut at = 0usize;
    for (k, (&n, &t0)) in counts.iter().zip(starts).enumerate() {
        if n == 0 {
            continue;
        }
        let mut t1 = t0 + 0.35 * n as f32 + 0.1;
        if let Some(&next) = starts[k + 1..].iter().zip(&counts[k + 1..]).find(|(_, &c)| c > 0).map(|(t, _)| t) {
            t1 = t1.min(next);
        }
        if let Some(&(_, b)) = islands.iter().find(|(a, b)| *a <= t0 + 1e-3 && t0 < *b) {
            t1 = t1.min(b);
        }
        let t1 = t1.max(t0 + 0.04 * n as f32);
        let w: f32 = syls[at..at + n].iter().map(|s| s.weight).sum::<f32>().max(1e-6);
        let mut t = t0;
        for (j, s) in syls[at..at + n].iter().enumerate() {
            let d = (t1 - t0) * s.weight / w;
            segs.push(Seg { t0: t, t1: t + d, syl: at + j, head: true });
            t += d;
        }
        at += n;
    }
    segs
}

/// Places the syllables of `clauses` inside `islands` (see the module notes). Returns the segments and the method.
pub fn align(clauses: &[Vec<Syl>], islands: &[(f32, f32)]) -> (Vec<Seg>, &'static str) {
    let flat: Vec<&Syl> = clauses.iter().flatten().collect();
    let mut segs = Vec::new();
    if flat.is_empty() || islands.is_empty() {
        return (segs, "none");
    }
    if clauses.len() == islands.len() {
        let mut base = 0;
        for (c, &(a, b)) in clauses.iter().zip(islands) {
            let w: f32 = c.iter().map(|s| s.weight).sum();
            let mut t = a;
            for (k, s) in c.iter().enumerate() {
                let d = (b - a) * s.weight / w;
                segs.push(Seg { t0: t, t1: t + d, syl: base + k, head: true });
                t += d;
            }
            base += c.len();
        }
        return (segs, "clause");
    }
    if let Some(segs) = align_grouped(clauses, islands) {
        return (segs, "grouped");
    }
    let all: Vec<(usize, f32)> = flat.iter().enumerate().map(|(k, s)| (k, s.weight)).collect();
    (spread(&all, islands), "voiced")
}

/// Walks syllables `(index, weight)` along the concatenated voiced time of `islands`, in proportion to weight.
fn spread(syls: &[(usize, f32)], islands: &[(f32, f32)]) -> Vec<Seg> {
    let mut segs = Vec::new();
    if syls.is_empty() || islands.is_empty() {
        return segs;
    }
    let voiced: f32 = islands.iter().map(|(a, b)| b - a).sum();
    let wsum: f32 = syls.iter().map(|s| s.1).sum::<f32>().max(1e-6);
    let mut isl = 0usize;
    let mut t = islands[0].0;
    for &(k, w) in syls {
        let mut rem = voiced * w / wsum;
        let mut head = true;
        while rem > 1e-6 && isl < islands.len() {
            let end = islands[isl].1;
            let take = rem.min(end - t);
            if take > 1e-6 {
                segs.push(Seg { t0: t, t1: t + take, syl: k, head });
                head = false;
            }
            rem -= take;
            t += take;
            if end - t <= 1e-6 {
                isl += 1;
                if isl < islands.len() {
                    t = islands[isl].0;
                }
            }
        }
    }
    segs
}

/// Splits `n` items into `m` contiguous non-empty groups at the lowest total `cost(group, from, to)`
/// (`to` exclusive). Returns the group starts plus `n`.
fn partition(n: usize, m: usize, cost: impl Fn(usize, usize, usize) -> f32) -> Option<Vec<usize>> {
    if m == 0 || n < m {
        return None;
    }
    let inf = f32::INFINITY;
    // best[k][i]: first k groups cover items 0..i
    let mut best = vec![vec![inf; n + 1]; m + 1];
    let mut from = vec![vec![0usize; n + 1]; m + 1];
    best[0][0] = 0.0;
    for k in 1..=m {
        for i in k..=n - (m - k) {
            for j in (k - 1)..i {
                if best[k - 1][j] == inf {
                    continue;
                }
                let c = best[k - 1][j] + cost(k - 1, j, i);
                if c < best[k][i] {
                    best[k][i] = c;
                    from[k][i] = j;
                }
            }
        }
    }
    if best[m][n] == inf {
        return None;
    }
    let mut cuts = vec![n];
    let mut i = n;
    for k in (1..=m).rev() {
        i = from[k][i];
        cuts.push(i);
    }
    cuts.reverse();
    Some(cuts)
}

/// Clause and island counts differ (a pause inside a sentence, or two sentences said in one breath):
/// groups neighbouring islands (or clauses) so each clause still lands on its own stretch of speech.
/// Cuts prefer long pauses; gives up (None) when some group's speaking time is off by more than 3x.
fn align_grouped(clauses: &[Vec<Syl>], islands: &[(f32, f32)]) -> Option<Vec<Seg>> {
    let weights: Vec<f32> = clauses.iter().map(|c| c.iter().map(|s| s.weight).sum()).collect();
    if weights.iter().any(|w| *w <= 0.0) {
        return None;
    }
    let total_w: f32 = weights.iter().sum();
    let durs: Vec<f32> = islands.iter().map(|(a, b)| (b - a).max(1e-3)).collect();
    let total_d: f32 = durs.iter().sum();
    let ratio = |d: f32, w: f32| (d / total_d) / (w / total_w);
    let mut base = vec![0usize; clauses.len() + 1];
    for (k, c) in clauses.iter().enumerate() {
        base[k + 1] = base[k] + c.len();
    }
    let syls_of = |k: usize| -> Vec<(usize, f32)> { clauses[k].iter().enumerate().map(|(i, s)| (base[k] + i, s.weight)).collect() };
    let mut segs = Vec::new();
    if islands.len() > clauses.len() {
        let gaps: Vec<f32> = (0..islands.len()).map(|j| if j == 0 { 0.0 } else { (islands[j].0 - islands[j - 1].1).max(0.0) }).collect();
        let gmax = gaps.iter().cloned().fold(1e-3, f32::max);
        let cuts = partition(islands.len(), clauses.len(), |k, j, i| {
            let d: f32 = durs[j..i].iter().sum();
            let r = ratio(d, weights[k]).ln();
            r * r - if k > 0 { gaps[j] / gmax } else { 0.0 }
        })?;
        for k in 0..clauses.len() {
            let d: f32 = durs[cuts[k]..cuts[k + 1]].iter().sum();
            let r = ratio(d, weights[k]);
            if !(1.0 / 3.0..=3.0).contains(&r) {
                return None;
            }
        }
        for k in 0..clauses.len() {
            segs.extend(spread(&syls_of(k), &islands[cuts[k]..cuts[k + 1]]));
        }
    } else {
        let cuts = partition(clauses.len(), islands.len(), |k, j, i| {
            let w: f32 = weights[j..i].iter().sum();
            let r = ratio(durs[k], w).ln();
            r * r
        })?;
        for k in 0..islands.len() {
            let w: f32 = weights[cuts[k]..cuts[k + 1]].iter().sum();
            let r = ratio(durs[k], w);
            if !(1.0 / 3.0..=3.0).contains(&r) {
                return None;
            }
        }
        for k in 0..islands.len() {
            let syls: Vec<(usize, f32)> = (cuts[k]..cuts[k + 1]).flat_map(syls_of).collect();
            segs.extend(spread(&syls, &islands[k..k + 1]));
        }
    }
    Some(segs)
}

// ───────────────────────────── frames ─────────────────────────────

/// Morph key names for each channel; `None` drops the channel.
#[derive(Clone, Debug)]
pub struct Names {
    pub jaw: Option<String>,
    pub vis: [Option<String>; 5],
    pub blink: [Option<String>; 2],
    /// eyebrow raise (only written with `perform`)
    pub brow: Option<String>,
}

impl Names {
    pub fn preset(p: &str) -> Result<Names> {
        let s = |x: &str| Some(x.to_string());
        Ok(match p {
            "autorig" | "auto-rig" | "arp" => Names {
                jaw: s("jaw_open"),
                vis: [s("viseme_aa"), s("viseme_ih"), s("viseme_ou"), s("viseme_ee"), s("viseme_oh")],
                blink: [s("blink_l"), s("blink_r")],
                brow: s("brow_raise"),
            },
            "vrm" => Names { jaw: None, vis: [s("aa"), s("ih"), s("ou"), s("ee"), s("oh")], blink: [s("blinkLeft"), s("blinkRight")], brow: None },
            "jaw" => Names { jaw: s("jaw_open"), vis: [None, None, None, None, None], blink: [s("blink_l"), s("blink_r")], brow: s("brow_raise") },
            _ => bail!("lipsync: unknown --names \"{p}\" (autorig, vrm, jaw)"),
        })
    }
    /// `aa=Mouth_A,jaw=-,blink_l=EyeClose_L`
    pub fn apply_map(&mut self, map: &str) -> Result<()> {
        for kv in map.split(',').map(str::trim).filter(|x| !x.is_empty()) {
            let (k, v) = kv.split_once('=').with_context(|| format!("--map: \"{kv}\" is not key=name"))?;
            let v = if v.trim() == "-" { None } else { Some(v.trim().to_string()) };
            match k.trim() {
                "jaw" => self.jaw = v,
                "blink_l" => self.blink[0] = v,
                "blink_r" => self.blink[1] = v,
                "brow" => self.brow = v,
                key => {
                    let vi = Vis::ALL.iter().position(|x| x.key() == key).with_context(|| format!("--map: unknown key \"{key}\" (jaw, aa, ih, ou, ee, oh, blink_l, blink_r, brow)"))?;
                    self.vis[vi] = v;
                }
            }
        }
        Ok(())
    }
}

/// One spoken line.
#[derive(Deserialize, Debug, Clone, Default)]
#[serde(deny_unknown_fields)]
pub struct Clip {
    /// object index in scene.json, or its name (needs `scene`)
    pub object: Value,
    /// voice recording (WAV); without it the text is timed at an average speaking rate
    #[serde(default)]
    pub audio: Option<String>,
    #[serde(default)]
    pub text: Option<String>,
    /// auto (default), pt or en
    #[serde(default)]
    pub lang: Option<String>,
    /// video time in seconds where the line starts (same as the audio track's `start`)
    #[serde(default)]
    pub start: f32,
    /// held expression: morph key → weight
    #[serde(default)]
    pub expr: BTreeMap<String, f32>,
    /// known start of every word, in seconds of the line's audio (one per word of the text, digits spelled out),
    /// e.g. the word boundaries a TTS engine reports. They replace the estimate from speech islands.
    #[serde(default)]
    pub words: Option<Vec<f32>>,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    #[serde(default)]
    pub fps: Option<f32>,
    #[serde(default = "d_first")]
    pub first: i64,
    #[serde(default)]
    pub scene: Option<String>,
    #[serde(default)]
    pub names: Option<String>,
    #[serde(default)]
    pub map: Option<String>,
    /// language of every line that does not set its own (auto)
    #[serde(default)]
    pub lang: Option<String>,
    /// seeded blinks over each object's lines
    #[serde(default)]
    pub blink: bool,
    #[serde(default)]
    pub seed: u32,
    /// small seeded head motion (nods on stressed words, slow sway), brow raises and, with `blink`, blinks in the pauses
    #[serde(default)]
    pub perform: bool,
    /// with `perform`: rotate this bone (`set.<obj>.bones.<name>.rot`) instead of the whole object
    #[serde(default)]
    pub head_bone: Option<String>,
    pub lines: Vec<Clip>,
}
fn d_first() -> i64 {
    1
}

/// What one clip produced: per frame, morph weights for one object.
pub struct ClipOut {
    pub frames: BTreeMap<i64, BTreeMap<String, f32>>,
    pub report: Value,
    pub t_end: f32,
    /// video times of stressed moments (one per stretch of speech, at its loudest point)
    pub emph: Vec<f32>,
    /// video-time pauses between stretches of speech
    pub pauses: Vec<(f32, f32)>,
}

/// for JSON: f64 so the rounding survives serialization
fn r3(x: f32) -> f64 {
    ((x as f64) * 1000.0).round() / 1000.0
}

fn round3(x: f32) -> f32 {
    (x * 1000.0).round() / 1000.0
}

/// Timed syllables and audio for one clip, evaluated at any time.
struct Track {
    syls: Vec<Syl>,
    segs: Vec<Seg>,
    audio: Option<Analysis>,
    /// envelope without audio: syllable pulses
    synth: bool,
}

impl Track {
    /// (shape weights, jaw opening) at clip time t
    fn eval(&self, t: f32) -> ([f32; 5], f32) {
        let mut shape = [0f32; 5];
        let mut dip = 1.0f32;
        let mut round = 0.0f32;
        for s in &self.segs {
            let d = (s.t1 - s.t0).max(1e-3);
            let x = (0.04f32).min(0.3 * d);
            if t < s.t0 - x || t > s.t1 + x {
                continue;
            }
            let syl = &self.syls[s.syl];
            let wsum: f32 = syl.vis.iter().map(|v| v.1).sum::<f32>().max(1e-6);
            let mut a = s.t0;
            for (vi, (v, w)) in syl.vis.iter().enumerate() {
                let b = if vi + 1 == syl.vis.len() { s.t1 } else { a + d * w / wsum };
                let rise = if vi == 0 { smoothstep(a - x, a + x, t) } else { smoothstep(a - 0.5 * x, a + 0.5 * x, t) };
                let fall = if vi + 1 == syl.vis.len() { 1.0 - smoothstep(b - x, b + x, t) } else { 1.0 - smoothstep(b - 0.5 * x, b + 0.5 * x, t) };
                shape[v.idx()] += rise * fall;
                a = b;
            }
            if s.head {
                let cw = (0.05f32).min(0.3 * d);
                let near = 1.0 - smoothstep(0.0, cw, (t - s.t0).abs());
                match syl.onset {
                    Onset::Bilabial => dip *= 1.0 - near,
                    Onset::Labiodental => dip *= 1.0 - 0.65 * near,
                    Onset::Round => round = round.max(0.6 * near),
                    Onset::Open => {}
                }
            }
        }
        let env = match &self.audio {
            Some(a) => a.energy_at(t) * (1.0 - 0.55 * a.sib_at(t)),
            None if self.synth => {
                // no recording: open through each syllable, a little less at its edges
                let mut e = 0.0f32;
                for s in &self.segs {
                    let edge = (0.03f32).min(0.25 * (s.t1 - s.t0));
                    e = e.max(smoothstep(s.t0 - edge, s.t0 + edge, t) * (1.0 - smoothstep(s.t1 - edge, s.t1 + edge, t)));
                }
                0.75 * e
            }
            None => 0.0,
        };
        if self.segs.is_empty() {
            // audio only: colour from the band balance
            if let Some(a) = &self.audio {
                let b = a.bias_at(t);
                shape[Vis::A.idx()] = 1.0 - b.abs();
                if b > 0.0 {
                    shape[Vis::E.idx()] = 0.6 * b;
                    shape[Vis::I.idx()] = 0.4 * b;
                } else {
                    shape[Vis::O.idx()] = -0.6 * b;
                    shape[Vis::U.idx()] = -0.4 * b;
                }
            }
        }
        let total: f32 = shape.iter().sum();
        if total > 1.0 {
            shape.iter_mut().for_each(|v| *v /= total);
        }
        if round > 0.0 {
            shape.iter_mut().for_each(|v| *v *= 1.0 - round);
            shape[Vis::U.idx()] += round;
        }
        let open = env.clamp(0.0, 1.0) * dip;
        // 0.85: a speaking jaw rarely reaches the full-open pose its key was sculpted for
        let jaw: f32 = 0.85 * Vis::ALL.iter().map(|v| shape[v.idx()] * v.jaw()).sum::<f32>() * open;
        let gain = (open * 1.3).min(1.0);
        (shape.map(|v| (v * gain).clamp(0.0, 1.0)), jaw.clamp(0.0, 1.0))
    }
}

/// Small deterministic hash → [0, 1).
fn rand01(seed: u32, k: u32) -> f32 {
    let mut x = seed.wrapping_mul(0x9E37_79B9) ^ k.wrapping_mul(0x85EB_CA6B).rotate_left(13);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    (x >> 8) as f32 / (1u32 << 24) as f32
}

/// Blink closure 0..1 at time t: first blink 0.4–2.0 s in, then every 2–5.5 s, one in six doubled.
pub fn blink_at(seed: u32, t0: f32, t1: f32, t: f32) -> f32 {
    let mut b = t0 + 0.4 + 1.6 * rand01(seed, 0);
    let mut k = 1u32;
    let mut out = 0.0f32;
    while b < t1 {
        let shape = |c: f32| -> f32 {
            // 60 ms closing, 50 ms closed (longer than a 24 fps frame, so every blink is seen shut), 100 ms opening
            let u = t - c;
            if u < 0.0 || u > 0.21 {
                0.0
            } else if u < 0.06 {
                smoothstep(0.0, 0.06, u)
            } else if u < 0.11 {
                1.0
            } else {
                1.0 - smoothstep(0.11, 0.21, u)
            }
        };
        out = out.max(shape(b));
        if rand01(seed, k * 7 + 3) < 1.0 / 6.0 {
            out = out.max(shape(b + 0.27));
        }
        b += 2.0 + 3.5 * rand01(seed, k);
        k += 1;
        if b > t + 1.0 {
            break;
        }
    }
    out
}

fn resolve_object(obj: &Value, scene: Option<&Value>) -> Result<String> {
    match obj {
        Value::Number(n) => n.as_u64().map(|i| i.to_string()).context("lipsync: object index must be a non-negative integer"),
        Value::String(s) if s.parse::<usize>().is_ok() => Ok(s.clone()),
        Value::String(s) => {
            let sc = scene.with_context(|| format!("lipsync: object \"{s}\" is a name: pass --scene scene.json to look up its index (frames.jsonl uses indices)"))?;
            let objs = sc.get("objects").and_then(Value::as_array).context("lipsync: scene has no \"objects\" list")?;
            if let Some(i) = objs.iter().position(|o| o.get("name").and_then(Value::as_str) == Some(s.as_str())) {
                return Ok(i.to_string());
            }
            let names: Vec<&str> = objs.iter().filter_map(|o| o.get("name").and_then(Value::as_str)).collect();
            bail!("lipsync: no object named \"{s}\" in the scene (names: {})", names.join(", "))
        }
        _ => bail!("lipsync: object must be an index or a name"),
    }
}

/// Runs one clip: analysis, text, alignment and per-frame weights.
pub fn run_clip(c: &Clip, obj: String, fps: f32, first: i64, names: &Names, base: &Path) -> Result<ClipOut> {
    ensure!(c.audio.is_some() || c.text.as_deref().is_some_and(|t| !t.trim().is_empty()), "lipsync: a line needs audio, text or both");
    let text = c.text.clone().unwrap_or_default();
    let lang = match c.lang.as_deref() {
        Some(l) => Lang::parse(l)?,
        None => None,
    }
    .unwrap_or_else(|| detect_lang(&text));
    let cl = clauses(&text, lang);
    let syls: Vec<Syl> = cl.iter().flatten().cloned().collect();
    let (audio, islands, dur, synth) = match &c.audio {
        Some(p) => {
            let path = if Path::new(p).is_absolute() { Path::new(p).to_path_buf() } else { base.join(p) };
            let (sr, x) = read_wav_mono(&path)?;
            let a = analyze(sr, &x);
            let isl = a.islands.clone();
            let d = a.dur;
            (Some(a), isl, d, false)
        }
        None => {
            // average speaking rate: ~5.5 syllables/s in Portuguese, ~4.5 in English, 0.25 s between clauses
            let rate = if lang == Lang::Pt { 5.5 } else { 4.5 };
            let mut t = 0.1f32;
            let mut isl = Vec::new();
            for c in &cl {
                let d = c.iter().map(|s| s.weight).sum::<f32>() / rate;
                isl.push((t, t + d));
                t += d + 0.25;
            }
            (None, isl, t, true)
        }
    };
    let (segs, method) = match &c.words {
        Some(starts) => {
            let counts: Vec<usize> = word_list(&text, lang).iter().map(|(_, n)| *n).collect();
            ensure!(
                starts.len() == counts.len(),
                "lipsync: \"words\" has {} start times, the text has {} words (one per word, digits spelled out)",
                starts.len(),
                counts.len()
            );
            ensure!(starts.iter().all(|t| t.is_finite() && *t >= 0.0), "lipsync: word start times must be numbers >= 0");
            ensure!(starts.windows(2).all(|p| p[1] >= p[0]), "lipsync: word start times must not go back in time");
            ensure!(counts.iter().sum::<usize>() == syls.len(), "lipsync: the word split does not match the syllables");
            (align_words(&syls, &counts, starts, &islands), "words")
        }
        None => align(&cl, &islands),
    };
    let track = Track { syls, segs, audio, synth };
    let mut frames: BTreeMap<i64, BTreeMap<String, f32>> = BTreeMap::new();
    let f0 = first + (c.start * fps).floor() as i64;
    let f1 = first + ((c.start + dur) * fps).ceil() as i64 + 1;
    let ease = 0.25f32;
    for f in f0..=f1 {
        let t = (f - first) as f32 / fps - c.start;
        // average three samples across the frame interval (motion-blur-like smoothing)
        let mut shape = [0f32; 5];
        let mut jaw = 0.0;
        for k in [-1.0f32 / 3.0, 0.0, 1.0 / 3.0] {
            let (s, j) = track.eval(t + k / fps);
            for i in 0..5 {
                shape[i] += s[i] / 3.0;
            }
            jaw += j / 3.0;
        }
        let mut m = BTreeMap::new();
        if f == f1 {
            shape = [0.0; 5];
            jaw = 0.0;
        }
        if let Some(n) = &names.jaw {
            m.insert(n.clone(), round3(jaw));
        }
        for v in Vis::ALL {
            if let Some(n) = &names.vis[v.idx()] {
                m.insert(n.clone(), round3(shape[v.idx()]));
            }
        }
        if !c.expr.is_empty() {
            let g = smoothstep(0.0, ease, t) * (1.0 - smoothstep(dur - ease, dur, t));
            for (k, w) in &c.expr {
                m.insert(k.clone(), round3(w * g));
            }
        }
        frames.insert(f, m);
    }
    // video time where each word starts (its first syllable's first piece)
    let mut words = Vec::new();
    let mut at = 0usize;
    for (w, n) in word_list(&text, lang) {
        if n > 0 {
            if let Some(sg) = track.segs.iter().find(|sg| sg.syl == at) {
                words.push(json!({"word": w, "t": r3(sg.t0 + c.start)}));
            }
        }
        at += n;
    }
    let report = json!({
        "words": words,
        "object": obj, "lang": lang.name(), "start": r3(c.start), "seconds": r3(dur),
        "mode": match (c.audio.is_some(), !track.syls.is_empty()) { (true, true) => "audio+text", (true, false) => "audio", _ => "text" },
        "alignment": method, "clauses": cl.len(), "syllables": track.syls.len(),
        "islands": islands.iter().map(|(a, b)| [r3(*a), r3(*b)]).collect::<Vec<_>>(),
        "segments": track.segs.iter().map(|s| json!({
            "t": [r3(s.t0 + c.start), r3(s.t1 + c.start)],
            "shape": track.syls[s.syl].vis.iter().map(|v| v.0.letter()).collect::<String>(),
            "onset": format!("{:?}", track.syls[s.syl].onset).to_lowercase(),
        })).collect::<Vec<_>>(),
    });
    // stressed moments: the loudest point of each stretch of speech (text-only: just after it starts), 1 s apart
    let mut emph: Vec<f32> = Vec::new();
    for &(a, b) in &islands {
        if b - a < 0.25 {
            continue;
        }
        let t = match &track.audio {
            Some(an) => {
                let mut best = (a, -1.0f32);
                let mut t = a;
                while t < b {
                    let e = an.energy_at(t);
                    if e > best.1 + 1e-4 {
                        best = (t, e);
                    }
                    t += 0.01;
                }
                best.0
            }
            None => a + 0.08,
        };
        if emph.last().is_none_or(|l| t - l >= 1.0) {
            emph.push(t);
        }
    }
    let mut pauses = Vec::new();
    let mut prev = 0.0f32;
    for &(a, b) in &islands {
        if a - prev >= 0.15 {
            pauses.push((c.start + prev, c.start + a));
        }
        prev = b;
    }
    if dur - prev >= 0.15 {
        pauses.push((c.start + prev, c.start + dur));
    }
    let emph = emph.into_iter().map(|t| c.start + t).collect();
    Ok(ClipOut { frames, report, t_end: c.start + dur, emph, pauses })
}

/// Seeded head rotation [pitch, yaw, roll] in radians at video time t: a slow sway plus a small nod
/// (forward and back over 0.6 s) on each stressed moment.
pub fn head_at(seed: u32, t: f32, emph: &[f32]) -> [f32; 3] {
    let tau = std::f32::consts::TAU;
    let wave = |k: u32, f: f32| {
        let p1 = rand01(seed, k) * tau;
        let p2 = rand01(seed, k + 1) * tau;
        0.6 * (t * f * tau + p1).sin() + 0.4 * (t * f * 2.3 * tau + p2).sin()
    };
    let mut pitch = 0.012 * wave(11, 0.23);
    let yaw = 0.03 * wave(21, 0.11);
    let roll = 0.015 * wave(31, 0.17);
    for (k, &e) in emph.iter().enumerate() {
        let u = t - e + 0.06;
        if (0.0..0.6).contains(&u) {
            pitch += (0.03 + 0.03 * rand01(seed, 100 + k as u32)) * (std::f32::consts::PI * u / 0.6).sin();
        }
    }
    [pitch, yaw, roll]
}

/// Brow raise 0..1 at video time t: up 0.1 s before each stressed moment, held, down over 0.4 s.
pub fn brow_at(seed: u32, t: f32, emph: &[f32]) -> f32 {
    let mut out = 0.0f32;
    for (k, &e) in emph.iter().enumerate() {
        let u = t - e + 0.1;
        if !(0.0..0.75).contains(&u) {
            continue;
        }
        let g = smoothstep(0.0, 0.1, u) * (1.0 - smoothstep(0.35, 0.75, u));
        out = out.max((0.35 + 0.35 * rand01(seed, 200 + k as u32)) * g);
    }
    out
}

/// Blink times between t0 and t1 that fall in pauses when one comes near: about every 2–5.5 s,
/// moved to the start of a pause up to 1 s early or 1.5 s late.
pub fn blink_times(seed: u32, t0: f32, t1: f32, pauses: &[(f32, f32)]) -> Vec<f32> {
    let mut out = Vec::new();
    let mut due = t0 + 0.4 + 1.6 * rand01(seed, 0);
    let mut k = 1u32;
    while due < t1 {
        let at = pauses.iter().map(|p| p.0 + 0.05).filter(|&s| s >= due - 1.0 && s <= due + 1.5 && s < t1).min_by(|a, b| (a - due).abs().total_cmp(&(b - due).abs())).unwrap_or(due);
        out.push(at);
        if rand01(seed, k * 7 + 3) < 1.0 / 6.0 {
            out.push(at + 0.27);
        }
        due = at + 2.0 + 3.5 * rand01(seed, k);
        k += 1;
    }
    out
}

/// Eye closure 0..1 at t for blinks starting at `times`: 60 ms closing, 50 ms shut, 100 ms opening.
fn blink_shape(times: &[f32], t: f32) -> f32 {
    times
        .iter()
        .map(|&c| {
            let u = t - c;
            if !(0.0..=0.21).contains(&u) {
                0.0
            } else if u < 0.06 {
                smoothstep(0.0, 0.06, u)
            } else if u < 0.11 {
                1.0
            } else {
                1.0 - smoothstep(0.11, 0.21, u)
            }
        })
        .fold(0.0, f32::max)
}

/// Shape-key names a GLB declares (`targetNames` of every mesh), or `None` when no primitive has morph targets.
pub fn glb_morph_names(path: &Path) -> Result<Option<std::collections::BTreeSet<String>>> {
    let g = gltf::Gltf::open(path).with_context(|| format!("lipsync: reading {}", path.display()))?;
    let mut names = std::collections::BTreeSet::new();
    let mut any = false;
    for m in g.meshes() {
        any |= m.primitives().any(|p| p.morph_targets().len() > 0);
        if let Some(v) = m.extras().as_ref().and_then(|e| serde_json::from_str::<Value>(e.get()).ok()) {
            for n in v.get("targetNames").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str) {
                names.insert(n.to_string());
            }
        }
    }
    Ok(any.then_some(names))
}

/// Shape keys of a GLB whose offsets are all zero in every primitive (created but never sculpted).
pub fn glb_empty_morphs(path: &Path) -> Result<BTreeSet<String>> {
    let (doc, buffers, _) = gltf::import(path).with_context(|| format!("lipsync: reading {}", path.display()))?;
    let mut seen: BTreeMap<String, bool> = BTreeMap::new();
    for m in doc.meshes() {
        let names: Vec<String> = m
            .extras()
            .as_ref()
            .and_then(|e| serde_json::from_str::<Value>(e.get()).ok())
            .and_then(|v| v.get("targetNames").and_then(Value::as_array).cloned())
            .unwrap_or_default()
            .iter()
            .map(|n| n.as_str().unwrap_or_default().to_string())
            .collect();
        for p in m.primitives() {
            let r = p.reader(|b| buffers.get(b.index()).map(|d| &d.0[..]));
            for (k, (pos, _, _)) in r.read_morph_targets().enumerate() {
                let Some(name) = names.get(k).filter(|n| !n.is_empty()) else { continue };
                let empty = pos.is_none_or(|mut it| it.all(|v| v.iter().all(|x| x.abs() < 1e-7)));
                *seen.entry(name.clone()).or_insert(true) &= empty;
            }
        }
    }
    Ok(seen.into_iter().filter(|(_, e)| *e).map(|(n, _)| n).collect())
}

/// Runs a spec and returns frames.jsonl lines (`f` + `set.<obj>.morph`, plus `rot` or `bones` with `perform`) and a report.
pub fn run_spec(spec: &Spec, base: &Path) -> Result<(Vec<Value>, Value)> {
    ensure!(!spec.lines.is_empty(), "lipsync: no lines");
    let (scene, scene_dir): (Option<Value>, PathBuf) = match &spec.scene {
        Some(p) => {
            // relative to the spec file, like the audio paths
            let path = if Path::new(p).is_absolute() { Path::new(p).to_path_buf() } else { base.join(p) };
            let v = serde_json::from_str(&std::fs::read_to_string(&path).with_context(|| p.clone())?).with_context(|| p.clone())?;
            (Some(v), path.parent().map(Path::to_path_buf).unwrap_or_default())
        }
        None => (None, PathBuf::new()),
    };
    let fps = spec.fps.or_else(|| scene.as_ref().and_then(|s| s.get("fps")).and_then(Value::as_f64).map(|x| x as f32)).unwrap_or(24.0);
    ensure!(fps > 0.0 && fps <= 240.0, "lipsync: fps must be in (0, 240]");
    let mut names = Names::preset(spec.names.as_deref().unwrap_or("autorig"))?;
    if let Some(m) = &spec.map {
        names.apply_map(m)?;
    }
    // per object: frame → key → weight (later lines win on overlap only where they speak)
    let mut per: BTreeMap<String, BTreeMap<i64, BTreeMap<String, f32>>> = BTreeMap::new();
    let mut spans: BTreeMap<String, (f32, f32)> = BTreeMap::new();
    let mut emph: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut pauses: BTreeMap<String, Vec<(f32, f32)>> = BTreeMap::new();
    let mut wanted: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut reports = Vec::new();
    for c in &spec.lines {
        let obj = resolve_object(&c.object, scene.as_ref())?;
        let mut c = c.clone();
        if c.lang.is_none() {
            c.lang = spec.lang.clone();
        }
        let out = run_clip(&c, obj.clone(), fps, spec.first, &names, base)?;
        let dst = per.entry(obj.clone()).or_default();
        for (f, m) in out.frames {
            let e = dst.entry(f).or_default();
            for (k, v) in m {
                wanted.entry(obj.clone()).or_default().insert(k.clone());
                let cur = e.entry(k).or_insert(0.0);
                *cur = cur.max(v);
            }
        }
        let sp = spans.entry(obj.clone()).or_insert((c.start, out.t_end));
        sp.0 = sp.0.min(c.start);
        sp.1 = sp.1.max(out.t_end);
        emph.entry(obj.clone()).or_default().extend(out.emph);
        pauses.entry(obj).or_default().extend(out.pauses);
        reports.push(out.report);
    }
    let mut rot_frames: BTreeMap<String, BTreeMap<i64, [f32; 3]>> = BTreeMap::new();
    for (obj, (t0, t1)) in &spans {
        let seed = spec.seed ^ obj.parse::<u32>().unwrap_or(0).wrapping_mul(2654435761);
        let f0 = spec.first + (t0 * fps).floor() as i64;
        let f1 = spec.first + (t1 * fps).ceil() as i64 + 1;
        let em = emph.get(obj).cloned().unwrap_or_default();
        let blinks = if spec.blink && spec.perform { Some(blink_times(seed, *t0, *t1, pauses.get(obj).map_or(&[][..], Vec::as_slice))) } else { None };
        let base_rot = if spec.perform && spec.head_bone.is_none() { Some(object_rot(scene.as_ref(), obj)?) } else { None };
        let dst = per.entry(obj.clone()).or_default();
        for f in f0..=f1 {
            let t = (f - spec.first) as f32 / fps;
            let e = dst.entry(f).or_default();
            if spec.blink {
                let b = round3(match &blinks {
                    Some(times) => blink_shape(times, t),
                    None => blink_at(seed, *t0, *t1, t),
                });
                for n in names.blink.iter().flatten() {
                    e.insert(n.clone(), b);
                    wanted.entry(obj.clone()).or_default().insert(n.clone());
                }
            }
            if spec.perform {
                if let Some(n) = &names.brow {
                    e.insert(n.clone(), round3(if f == f1 { 0.0 } else { brow_at(seed, t, &em) }));
                    wanted.entry(obj.clone()).or_default().insert(n.clone());
                }
                let h = if f == f1 { [0.0; 3] } else { head_at(seed, t, &em) };
                let r = match base_rot {
                    Some(b) => [b[0] + h[0], b[1] + h[1], b[2] + h[2]],
                    None => h,
                };
                rot_frames.entry(obj.clone()).or_default().insert(f, r.map(round3));
            }
        }
    }
    // shape keys the target does not have would silently do nothing at render time
    let mut warnings = Vec::new();
    if let Some(sc) = &scene {
        for (obj, keys) in &wanted {
            if let Some(w) = check_morphs(sc, &scene_dir, obj, keys)? {
                warnings.push(w);
            }
        }
    }
    // frames.jsonl is cumulative: keep only the keys that change from the previous frame of the same object
    let mut lines: BTreeMap<i64, Map<String, Value>> = BTreeMap::new();
    for (obj, frames) in &per {
        let mut prev: BTreeMap<String, f32> = BTreeMap::new();
        let mut prev_rot: Option<[f32; 3]> = None;
        let rots = rot_frames.get(obj);
        for (f, m) in frames {
            let changed: Map<String, Value> = m.iter().filter(|(k, v)| prev.get(*k) != Some(*v)).map(|(k, v)| (k.clone(), json!(r3(*v)))).collect();
            for (k, v) in m {
                prev.insert(k.clone(), *v);
            }
            let mut d = Map::new();
            if !changed.is_empty() {
                d.insert("morph".into(), Value::Object(changed));
            }
            if let Some(r) = rots.and_then(|r| r.get(f)).filter(|r| Some(**r) != prev_rot) {
                prev_rot = Some(*r);
                let v = json!(r.map(r3));
                match &spec.head_bone {
                    Some(b) => {
                        d.insert("bones".into(), json!({b.as_str(): {"rot": v}}));
                    }
                    None => {
                        d.insert("rot".into(), v);
                    }
                }
            }
            if !d.is_empty() {
                lines.entry(*f).or_default().insert(obj.clone(), Value::Object(d));
            }
        }
    }
    // ...but every frame needs its own line: render draws only the frames listed
    let lo = per.values().filter_map(|m| m.keys().next()).min().copied().unwrap_or(spec.first);
    let hi = per.values().filter_map(|m| m.keys().next_back()).max().copied().unwrap_or(spec.first);
    let out: Vec<Value> = (lo..=hi)
        .map(|f| match lines.remove(&f) {
            Some(set) => json!({"f": f, "set": set}),
            None => json!({"f": f}),
        })
        .collect();
    let report = json!({"fps": r3(fps), "first": spec.first, "lines": reports, "warnings": warnings});
    Ok((out, report))
}

/// The object's numeric `rot` in scene.json (radians), [0, 0, 0] when absent. `perform` adds its motion to it.
fn object_rot(scene: Option<&Value>, obj: &str) -> Result<[f32; 3]> {
    let sc = scene.context("lipsync --perform turns the whole object: pass --scene (for its base rotation) or --head-bone <bone>")?;
    let o = obj.parse::<usize>().ok().and_then(|i| sc.get("objects")?.as_array()?.get(i).cloned()).with_context(|| format!("lipsync: object {obj} is not in the scene"))?;
    match o.get("rot") {
        None | Some(Value::Null) => Ok([0.0; 3]),
        Some(Value::Array(a)) if a.len() == 3 && a.iter().all(Value::is_number) => Ok([0, 1, 2].map(|i| a[i].as_f64().unwrap_or(0.0) as f32)),
        Some(_) => bail!("lipsync --perform: object {obj} has a non-numeric \"rot\" in the scene; use --head-bone <bone> to move the head bone instead"),
    }
}

/// A warning when object `obj` is a GLB without some of `keys` as shape keys (or without any).
fn check_morphs(scene: &Value, dir: &Path, obj: &str, keys: &BTreeSet<String>) -> Result<Option<String>> {
    let Some(o) = obj.parse::<usize>().ok().and_then(|i| scene.get("objects")?.as_array()?.get(i)) else {
        return Ok(None);
    };
    let label = match o.get("name").and_then(Value::as_str) {
        Some(n) => format!("object \"{n}\" ({obj})"),
        None => format!("object {obj}"),
    };
    let path = match (o.get("kind").and_then(Value::as_str), o.get("path").and_then(Value::as_str)) {
        (Some("glb"), Some(p)) if p.to_ascii_lowercase().ends_with(".glb") || p.to_ascii_lowercase().ends_with(".gltf") => {
            if Path::new(p).is_absolute() { PathBuf::from(p) } else { dir.join(p) }
        }
        (Some("glb"), _) => return Ok(None),
        _ => return Ok(Some(format!("{label} is not a GLB, so it has no shape keys for the mouth"))),
    };
    let keys: BTreeSet<String> = keys.iter().filter(|k| k.parse::<usize>().is_err()).cloned().collect();
    Ok(match glb_morph_names(&path)? {
        None => Some(format!(
            "{label}: {} has no shape keys, so the mouth will not move; give it jaw_open/viseme_* (auto-rig `arp-clone face-shapes` or its Blender \"Prepare Face\" button)",
            path.display()
        )),
        Some(have) => {
            let mut out = Vec::new();
            let miss: Vec<String> = keys.difference(&have).cloned().collect();
            if !miss.is_empty() {
                let list: Vec<String> = have.iter().cloned().collect();
                out.push(format!("{label} has no shape key named {} (it has: {}); rename them with --names or --map", miss.join(", "), list.join(", ")));
            }
            let empty: Vec<String> = keys.intersection(&glb_empty_morphs(&path)?).cloned().collect();
            if !empty.is_empty() {
                out.push(format!(
                    "{label}: shape key{} {} {} empty (all offsets zero), so {} not move; sculpt {} (auto-rig \"Prepare Face\" fills the mouth and brows, not blinks)",
                    if empty.len() > 1 { "s" } else { "" },
                    empty.join(", "),
                    if empty.len() > 1 { "are" } else { "is" },
                    if empty.len() > 1 { "they will" } else { "it will" },
                    if empty.len() > 1 { "them" } else { "it" }
                ));
            }
            (!out.is_empty()).then(|| out.join("; "))
        }
    })
}

/// Merges lipsync lines into existing frames: `set.<obj>.morph` and `bones` entries are added or replaced,
/// everything else kept. Refuses to overwrite a `rot` or a bone that the existing frames already animate.
pub fn merge(existing: Vec<Value>, track: Vec<Value>) -> Result<Vec<Value>> {
    let mut by_f: BTreeMap<i64, Value> = BTreeMap::new();
    for (i, l) in existing.into_iter().enumerate() {
        let f = l.get("f").and_then(Value::as_i64).with_context(|| format!("--into line {}: no integer \"f\"", i + 1))?;
        if by_f.insert(f, l).is_some() {
            bail!("--into: frame {f} appears twice");
        }
    }
    // what the existing frames already move (object → "rot" / bone names)
    let mut taken: BTreeSet<(String, String)> = BTreeSet::new();
    for l in by_f.values() {
        for (obj, d) in l.get("set").and_then(Value::as_object).into_iter().flatten() {
            if d.get("rot").is_some() {
                taken.insert((obj.clone(), "rot".into()));
            }
            for b in d.get("bones").and_then(Value::as_object).into_iter().flatten().map(|(b, _)| b) {
                taken.insert((obj.clone(), format!("bone {b}")));
            }
        }
    }
    for t in &track {
        for (obj, d) in t["set"].as_object().into_iter().flatten() {
            let mut moves: Vec<String> = d.get("bones").and_then(Value::as_object).into_iter().flatten().map(|(b, _)| format!("bone {b}")).collect();
            if d.get("rot").is_some() {
                moves.push("rot".into());
            }
            if let Some(m) = moves.into_iter().find(|m| taken.contains(&(obj.clone(), m.clone()))) {
                bail!("--into already animates object {obj}'s {m}; --perform would overwrite it (drop --perform, or pick another --head-bone)");
            }
        }
    }
    for t in track {
        let f = t["f"].as_i64().unwrap_or_default();
        let line = by_f.entry(f).or_insert_with(|| json!({"f": f}));
        let lo = line.as_object_mut().context("--into: a line is not an object")?;
        let set = lo.entry("set").or_insert_with(|| json!({})).as_object_mut().context("--into: \"set\" is not an object")?;
        for (obj, d) in t["set"].as_object().into_iter().flatten() {
            let od = set.entry(obj.clone()).or_insert_with(|| json!({})).as_object_mut().context("--into: a set entry is not an object")?;
            for key in ["morph", "bones"] {
                if let Some(src) = d.get(key).and_then(Value::as_object) {
                    let dst = od.entry(key).or_insert_with(|| json!({})).as_object_mut().with_context(|| format!("--into: \"{key}\" is not an object"))?;
                    for (k, v) in src {
                        dst.insert(k.clone(), v.clone());
                    }
                }
            }
            if let Some(r) = d.get("rot") {
                od.insert("rot".into(), r.clone());
            }
        }
    }
    Ok(by_f.into_values().collect())
}

fn read_jsonl(path: &str) -> Result<Vec<Value>> {
    let text = std::fs::read_to_string(path).with_context(|| path.to_string())?;
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(i, l)| serde_json::from_str(l).with_context(|| format!("{path}:{}", i + 1)))
        .collect()
}

/// `--words`: a JSON array inline or in a file, of numbers or of objects with `t` (the `--markers` output works).
fn parse_words(s: &str) -> Result<Vec<f32>> {
    let src = if s.trim_start().starts_with('[') { s.to_string() } else { std::fs::read_to_string(s).with_context(|| s.to_string())? };
    let v: Value = serde_json::from_str(&src).context("--words: JSON array of start times")?;
    let items = match &v {
        Value::Array(a) => a.clone(),
        Value::Object(o) => o.get("words").and_then(|w| w.as_array()).cloned().context("--words: expected an array")?,
        _ => anyhow::bail!("--words: expected an array"),
    };
    items
        .iter()
        .map(|x| x.as_f64().or_else(|| x.get("t").and_then(|t| t.as_f64())).map(|t| t as f32).context("--words: each item is a number or {\"t\": seconds}"))
        .collect()
}

fn parse_expr(s: &str) -> Result<BTreeMap<String, f32>> {
    let mut m = BTreeMap::new();
    for kv in s.split(',').map(str::trim).filter(|x| !x.is_empty()) {
        let (k, v) = kv.split_once('=').with_context(|| format!("--expr: \"{kv}\" is not key=weight"))?;
        m.insert(k.trim().to_string(), v.trim().parse::<f32>().with_context(|| format!("--expr {kv}"))?);
    }
    Ok(m)
}

pub fn run_cli(a: &[String]) -> Result<()> {
    let get = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1).cloned());
    let has = |k: &str| a.iter().any(|x| x == k);
    let out = get("--out").context("lipsync: missing --out <frames.jsonl>")?;
    let (spec, base) = if let Some(js) = get("--spec-json") {
        let s: Spec = serde_json::from_str(&js).context("--spec-json")?;
        (s, std::env::current_dir()?)
    } else if let Some(sp) = get("--spec") {
        let s: Spec = serde_json::from_str(&std::fs::read_to_string(&sp).with_context(|| sp.clone())?).with_context(|| sp.clone())?;
        (s, Path::new(&sp).parent().unwrap_or(Path::new(".")).to_path_buf())
    } else {
        let audio = a.get(2).filter(|x| !x.starts_with("--")).cloned();
        let text = match (get("--text"), get("--text-file")) {
            (Some(t), _) => Some(t),
            (None, Some(p)) => Some(std::fs::read_to_string(&p).with_context(|| p.clone())?),
            _ => None,
        };
        let object = get("--object").context("lipsync: missing --object <index|name>")?;
        let clip = Clip {
            object: Value::String(object),
            audio,
            text,
            lang: None,
            start: get("--start").map(|s| s.parse().with_context(|| format!("--start {s}"))).transpose()?.unwrap_or(0.0),
            expr: get("--expr").map(|s| parse_expr(&s)).transpose()?.unwrap_or_default(),
            words: get("--words").map(|w| parse_words(&w)).transpose()?,
        };
        let spec = Spec {
            fps: get("--fps").map(|s| s.parse().with_context(|| format!("--fps {s}"))).transpose()?,
            first: get("--first").map(|s| s.parse().with_context(|| format!("--first {s}"))).transpose()?.unwrap_or(1),
            scene: get("--scene"),
            names: get("--names"),
            map: get("--map"),
            lang: get("--lang"),
            blink: has("--blink"),
            seed: get("--seed").map(|s| s.parse().with_context(|| format!("--seed {s}"))).transpose()?.unwrap_or(0),
            perform: has("--perform"),
            head_bone: get("--head-bone"),
            lines: vec![clip],
        };
        (spec, std::env::current_dir()?)
    };
    let (mut lines, report) = run_spec(&spec, &base)?;
    if let Some(into) = get("--into") {
        lines = merge(read_jsonl(&into)?, lines)?;
    }
    let mut s = String::new();
    for l in &lines {
        s.push_str(&serde_json::to_string(l)?);
        s.push('\n');
    }
    std::fs::write(&out, s).with_context(|| out.clone())?;
    if let Some(tl) = get("--timeline") {
        std::fs::write(&tl, serde_json::to_string_pretty(&report)?).with_context(|| tl.clone())?;
    }
    if let Some(mk) = get("--markers") {
        std::fs::write(&mk, serde_json::to_string_pretty(&word_markers(&report))?).with_context(|| mk.clone())?;
    }
    let summary: Vec<Value> = report["lines"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|r| json!({"object": r["object"], "lang": r["lang"], "mode": r["mode"], "alignment": r["alignment"], "syllables": r["syllables"], "islands": r["islands"].as_array().map_or(0, Vec::len), "seconds": r["seconds"]}))
        .collect();
    for w in report["warnings"].as_array().into_iter().flatten() {
        eprintln!("{}", json!({"ev": "warn", "msg": w}));
    }
    eprintln!("{}", json!({"ev": "done", "out": out, "frames": lines.len(), "fps": report["fps"], "lines": summary, "warnings": report["warnings"]}));
    Ok(())
}

/// `{"markers": {"w1_hello": 0.42, ...}}` from a run's report: one marker per spoken word, numbered across all lines
/// in time order, in video seconds (scene `markers_from` reads this file; `anim` keys then take `"@w1_hello"`).
pub fn word_markers(report: &Value) -> Value {
    let mut all: Vec<(f64, String)> = Vec::new();
    for l in report["lines"].as_array().into_iter().flatten() {
        for w in l["words"].as_array().into_iter().flatten() {
            if let (Some(t), Some(word)) = (w["t"].as_f64(), w["word"].as_str()) {
                all.push((t, word.to_string()));
            }
        }
    }
    all.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut m = Map::new();
    for (i, (t, w)) in all.iter().enumerate() {
        m.insert(word_id(i + 1, w), json!(t));
    }
    json!({"markers": m})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_become_markers_in_time_order() {
        assert_eq!(word_list("Hello, world 2!", Lang::En).iter().map(|w| w.0.as_str()).collect::<Vec<_>>(), ["hello", "world", "two"]);
        assert_eq!(word_id(3, "p\u{e3}o-doce"), "w3_paodoce");
        let spec: Spec = serde_json::from_str(r#"{"fps": 24, "lines": [{"object": 0, "text": "one two three", "lang": "en"}]}"#).unwrap();
        let (_, rep) = run_spec(&spec, Path::new(".")).unwrap();
        let mk = word_markers(&rep);
        let m = mk["markers"].as_object().unwrap();
        let (a, b, c) = (m["w1_one"].as_f64().unwrap(), m["w2_two"].as_f64().unwrap(), m["w3_three"].as_f64().unwrap());
        assert!(a < b && b < c, "{mk}");
    }

    fn shapes(s: &[Syl]) -> Vec<String> {
        s.iter().map(|x| x.vis.iter().map(|v| v.0.letter()).collect()).collect()
    }

    #[test]
    fn portuguese_words_follow_brazilian_vowels() {
        assert_eq!(shapes(&pt_word("tudo")), ["U", "U"]); // pt-ok
        assert_eq!(shapes(&pt_word("leite")), ["EI", "I"]); // pt-ok
        assert_eq!(shapes(&pt_word("p\u{e3}o")), ["AU"]);
        assert_eq!(pt_word("p\u{e3}o")[0].onset, Onset::Bilabial);
        assert_eq!(shapes(&pt_word("bem")), ["EI"]);
        assert_eq!(shapes(&pt_word("brasil")), ["A", "IU"]); // pt-ok
        assert_eq!(shapes(&pt_word("que")), ["I"]);
        assert_eq!(shapes(&pt_word("guerra")), ["E", "A"]); // pt-ok
        assert_eq!(pt_word("quatro")[0].onset, Onset::Round); // pt-ok
        assert_eq!(shapes(&pt_word("falam")), ["A", "AU"]); // pt-ok
        assert_eq!(pt_word("falam")[0].onset, Onset::Labiodental); // pt-ok
        assert_eq!(shapes(&pt_word("dia")), ["I", "A"]);
        assert_eq!(shapes(&pt_word("caf\u{e9}")), ["A", "E"]);
    }

    #[test]
    fn english_words_use_spelling_rules() {
        assert_eq!(shapes(&en_word("make")), ["EI"]);
        assert_eq!(shapes(&en_word("the")), ["A"]);
        assert_eq!(shapes(&en_word("night")), ["AI"]);
        assert_eq!(shapes(&en_word("we")), ["I"]);
        assert_eq!(en_word("we")[0].onset, Onset::Round);
        assert_eq!(shapes(&en_word("table")), ["EI", "A"]);
        assert_eq!(shapes(&en_word("hello")), ["E", "OU"]);
        assert_eq!(shapes(&en_word("cat")), ["A"]);
        assert_eq!(shapes(&en_word("see")), ["I"]);
        assert_eq!(shapes(&en_word("about")), ["A", "AU"]);
        assert_eq!(shapes(&en_word("played")), ["EI"]);
        assert_eq!(shapes(&en_word("happy")), ["A", "I"]);
        assert_eq!(shapes(&en_word("my")), ["AI"]);
        assert_eq!(en_word("my")[0].onset, Onset::Bilabial);
        assert_eq!(shapes(&en_word("bird")), ["E"]);
    }

    #[test]
    fn clauses_split_at_punctuation_and_spell_digits() {
        let c = clauses("Ol\u{e1}, tudo bem? Sim.", Lang::Pt); // pt-ok
        assert_eq!(c.len(), 3);
        assert_eq!(clauses("Hi there, I'm 7.", Lang::En).len(), 2);
        assert_eq!(clauses("2", Lang::En).len(), 1);
        assert_eq!(shapes(&clauses("2", Lang::En)[0]), ["U"]);
    }

    #[test]
    fn english_contractions_keep_their_vowels() {
        let c = |t: &str| shapes(&clauses(t, Lang::En)[0]);
        assert_eq!(c("I'm"), ["AI"]);
        assert_eq!(c("I\u{2019}ll"), ["AI"]);
        assert_eq!(c("don't"), ["OU"]);
        assert_eq!(c("you're"), ["U"]);
        assert_eq!(c("isn't"), ["I", "A"]);
        assert_eq!(c("it's"), ["I"]);
    }

    #[test]
    fn detects_language_on_short_lines() {
        for pt in ["Oi, tudo bem?", "Bom dia, Maria.", "Sim, obrigado!", "Vamos?", "E agora?"] { // pt-ok
            assert_eq!(detect_lang(pt), Lang::Pt, "{pt}");
        }
        for en in ["No, I do not know.", "Hi there!", "Good morning, Maria.", "Yes, please.", "I'm here."] {
            assert_eq!(detect_lang(en), Lang::En, "{en}");
        }
    }

    #[test]
    fn detects_language() {
        assert_eq!(detect_lang("Oi, tudo bem com voc\u{ea}? Eu n\u{e3}o sei."), Lang::Pt); // pt-ok
        assert_eq!(detect_lang("What is the plan for this week?"), Lang::En);
    }

    /// Voice-like test signal: `parts` of (seconds, kind) where kind 0 = silence, 1 = voiced, 2 = hiss.
    fn signal(sr: u32, parts: &[(f32, u8)]) -> Vec<f32> {
        let mut x = Vec::new();
        let mut seed = 1u32;
        for &(d, kind) in parts {
            let n = (d * sr as f32) as usize;
            for i in 0..n {
                let t = i as f32 / sr as f32;
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (seed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0;
                x.push(match kind {
                    1 => 0.3 * (2.0 * std::f32::consts::PI * 140.0 * t).sin() + 0.15 * (2.0 * std::f32::consts::PI * 700.0 * t).sin(),
                    2 => 0.12 * noise,
                    _ => 0.0005 * noise,
                });
            }
        }
        x
    }

    #[test]
    fn analysis_finds_islands_and_hiss() {
        let sr = 24000;
        let x = signal(sr, &[(0.3, 0), (0.5, 1), (0.3, 0), (0.3, 2), (0.3, 1), (0.3, 0)]);
        let a = analyze(sr, &x);
        assert_eq!(a.islands.len(), 2, "{:?}", a.islands);
        assert!((a.islands[0].0 - 0.3).abs() < 0.05 && (a.islands[0].1 - 0.8).abs() < 0.05, "{:?}", a.islands);
        assert!((a.islands[1].0 - 1.1).abs() < 0.05 && (a.islands[1].1 - 1.7).abs() < 0.05, "{:?}", a.islands);
        assert_eq!(a.energy_at(0.15), 0.0);
        assert_eq!(a.energy_at(0.95), 0.0);
        assert!(a.energy_at(0.55) > 0.5);
        assert!(a.sib_at(1.25) > 0.8, "hiss {}", a.sib_at(1.25));
        assert!(a.sib_at(0.55) < 0.1);
    }

    #[test]
    fn alignment_keeps_syllables_inside_islands() {
        let cl = clauses("Bom dia, Maria.", Lang::Pt); // pt-ok
        let isl = [(0.2, 0.6), (0.9, 1.5)];
        let (segs, how) = align(&cl, &isl);
        assert_eq!(how, "clause");
        assert!(segs.iter().all(|s| isl.iter().any(|&(a, b)| s.t0 >= a - 1e-4 && s.t1 <= b + 1e-4)));
        // more stretches of speech than clauses: neighbours are grouped, cut at the longest pause
        let isl3 = [(0.2, 0.5), (0.55, 0.8), (1.3, 1.9)];
        let (segs, how) = align(&cl, &isl3);
        assert_eq!(how, "grouped");
        assert_eq!(segs.iter().filter(|s| s.head).count(), cl.iter().flatten().count());
        assert!(segs.iter().all(|s| isl3.iter().any(|&(a, b)| s.t0 >= a - 1e-4 && s.t1 <= b + 1e-4)));
        let n0 = cl[0].len();
        assert!(segs.iter().filter(|s| s.syl < n0).all(|s| s.t1 <= 0.8 + 1e-4), "\"Bom dia\" stays before the long pause"); // pt-ok
        assert!(segs.iter().filter(|s| s.syl >= n0).all(|s| s.t0 >= 1.3 - 1e-4));
        // fewer stretches than clauses: clauses said in one breath share a stretch
        let cl3 = clauses("Oi. Tudo bem? Que bom.", Lang::Pt); // pt-ok
        let (segs, how) = align(&cl3, &[(0.1, 0.4), (1.0, 2.1)]);
        assert_eq!(how, "grouped");
        assert!(segs.iter().filter(|s| s.syl == 0).all(|s| s.t1 <= 0.4 + 1e-4), "\"Oi\" alone in the short stretch");
        // grouping that cannot fit (speaking time off by more than 3x) falls back to spreading
        let lop = clauses("Oi. Bom dia minha querida amiga Maria tudo bem", Lang::Pt); // pt-ok
        let (_, how) = align(&lop, &[(0.0, 1.0), (1.2, 2.2), (2.4, 3.4)]);
        assert_eq!(how, "voiced");
    }

    fn write_wav(path: &Path, sr: u32, x: &[f32]) {
        let st: Vec<[f32; 2]> = x.iter().map(|&s| [s, s]).collect();
        crate::video::write_wav_stereo(path, sr, &st).unwrap();
    }

    #[test]
    fn wav_roundtrip_mono() {
        let dir = std::env::temp_dir().join(format!("lampiao_lipsync_wav_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("v.wav");
        let x = signal(16000, &[(0.2, 1)]);
        write_wav(&p, 16000, &x);
        let (sr, y) = read_wav_mono(&p).unwrap();
        assert_eq!(sr, 16000);
        assert_eq!(y.len(), x.len());
        assert!(x.iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-3));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn frames_close_in_silence_open_in_speech_and_merge() {
        let dir = std::env::temp_dir().join(format!("lampiao_lipsync_run_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let sr = 24000;
        write_wav(&dir.join("v.wav"), sr, &signal(sr, &[(0.3, 0), (0.6, 1), (0.4, 0), (0.6, 1), (0.3, 0)]));
        let spec = Spec {
            fps: Some(24.0),
            first: 1,
            scene: None,
            names: None,
            map: Some("oh=Mouth_O".into()),
            lang: None,
            blink: true,
            seed: 3,
            perform: false,
            head_bone: None,
            lines: vec![Clip { object: json!(2), audio: Some("v.wav".into()), text: Some("Hello there. How are you?".into()), lang: None, start: 1.0, expr: BTreeMap::from([("mouth_smile".into(), 0.4)]), words: None }],
        };
        let (lines, report) = run_spec(&spec, &dir).unwrap();
        assert_eq!(report["lines"][0]["lang"], "en");
        assert_eq!(report["lines"][0]["alignment"], "clause");
        // dense weights per frame, from the sparse cumulative lines
        let mut cur: BTreeMap<String, f64> = BTreeMap::new();
        let mut dense: BTreeMap<i64, BTreeMap<String, f64>> = BTreeMap::new();
        let fs: Vec<i64> = lines.iter().map(|l| l["f"].as_i64().unwrap()).collect();
        assert_eq!(fs, (fs[0]..=*fs.last().unwrap()).collect::<Vec<_>>(), "one line per frame, no gaps");
        for l in &lines {
            for (k, v) in l["set"]["2"]["morph"].as_object().into_iter().flatten() {
                cur.insert(k.clone(), v.as_f64().unwrap());
            }
            dense.insert(l["f"].as_i64().unwrap(), cur.clone());
        }
        let at = |t: f64| -> BTreeMap<String, f64> {
            let f = 1 + (t * 24.0).round() as i64;
            dense.range(..=f).next_back().map(|x| x.1.clone()).unwrap_or_default()
        };
        // clip time 0.6 (video 1.6) is mid-speech, 1.1 (video 2.1) is the pause
        assert!(at(1.6)["jaw_open"] > 0.1, "{:?}", at(1.6));
        assert_eq!(at(2.1)["jaw_open"], 0.0);
        assert!(at(1.6).contains_key("Mouth_O") && !at(1.6).contains_key("viseme_oh"));
        assert!(at(1.6)["mouth_smile"] > 0.39);
        let last = dense.values().next_back().unwrap();
        assert_eq!(last["jaw_open"], 0.0);
        assert!(dense.values().any(|m| m.get("blink_l").copied().unwrap_or(0.0) > 0.9));
        assert!(lines.first().unwrap()["f"].as_i64().unwrap() >= 24);
        // deterministic
        assert_eq!(run_spec(&spec, &dir).unwrap().0, lines);
        // merging keeps other keys
        let existing = vec![json!({"f": 30, "cam": {"lens": 35}, "set": {"2": {"loc": [0, 0, 1], "morph": {"other": 1}}}})];
        let merged = merge(existing, lines.clone()).unwrap();
        let l30 = merged.iter().find(|l| l["f"] == 30).unwrap();
        assert_eq!(l30["cam"]["lens"], 35);
        assert_eq!(l30["set"]["2"]["loc"], json!([0, 0, 1]));
        assert_eq!(l30["set"]["2"]["morph"]["other"], 1);
        // without perform nothing but morphs is written
        assert!(lines.iter().all(|l| l["set"]["2"].get("rot").is_none() && l["set"]["2"].get("bones").is_none()));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A glTF whose single mesh has one morph target, named `names` (none: no `targetNames`).
    fn tiny_gltf(dir: &Path, file: &str, names: Option<&[&str]>) {
        let mut bin = Vec::new();
        // positions, a target that moves, a target that is all zero (an unsculpted key)
        for v in [[0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.1], [0.0, 0.0, 0.1], [0.0, 0.0, 0.1], [0.0; 3], [0.0; 3], [0.0; 3]] {
            for x in v {
                bin.extend_from_slice(&x.to_le_bytes());
            }
        }
        std::fs::write(dir.join("tiny.bin"), &bin).unwrap();
        let mut mesh = json!({"primitives": [{"attributes": {"POSITION": 0}, "targets": [{"POSITION": 1}, {"POSITION": 2}]}]});
        if let Some(n) = names {
            mesh["extras"] = json!({"targetNames": n});
        }
        let g = json!({
            "asset": {"version": "2.0"},
            "buffers": [{"uri": "tiny.bin", "byteLength": 108}],
            "bufferViews": [{"buffer": 0, "byteLength": 36}, {"buffer": 0, "byteOffset": 36, "byteLength": 36}, {"buffer": 0, "byteOffset": 72, "byteLength": 36}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
                {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0.1], "max": [0, 0, 0.1]},
                {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [0, 0, 0]}
            ],
            "meshes": [mesh],
            "nodes": [{"mesh": 0}],
            "scenes": [{"nodes": [0]}]
        });
        std::fs::write(dir.join(file), serde_json::to_string(&g).unwrap()).unwrap();
    }

    #[test]
    fn warns_about_missing_shape_keys() {
        let dir = std::env::temp_dir().join(format!("lampiao_lipsync_keys_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        tiny_gltf(&dir, "named.gltf", Some(&["jaw_open"]));
        let names = glb_morph_names(&dir.join("named.gltf")).unwrap().unwrap();
        assert_eq!(names.into_iter().collect::<Vec<_>>(), vec!["jaw_open".to_string()]);
        let scene = json!({"objects": [{"kind": "cube", "name": "box"}, {"kind": "glb", "name": "face", "path": "named.gltf"}]});
        let keys: BTreeSet<String> = ["jaw_open", "viseme_aa", "3"].iter().map(|s| s.to_string()).collect();
        let w = check_morphs(&scene, &dir, "1", &keys).unwrap().unwrap();
        assert!(w.contains("viseme_aa") && !w.contains("named 3") && w.contains("it has: jaw_open"), "{w}");
        assert!(check_morphs(&scene, &dir, "1", &BTreeSet::from(["jaw_open".to_string()])).unwrap().is_none());
        assert!(check_morphs(&scene, &dir, "0", &keys).unwrap().unwrap().contains("not a GLB"));
        // a key that exists but was never sculpted is reported as empty
        tiny_gltf(&dir, "blank.gltf", Some(&["jaw_open", "blink_l"]));
        assert_eq!(glb_empty_morphs(&dir.join("blank.gltf")).unwrap().into_iter().collect::<Vec<_>>(), vec!["blink_l".to_string()]);
        let blank = json!({"objects": [{"kind": "glb", "name": "face", "path": "blank.gltf"}]});
        let both: BTreeSet<String> = ["jaw_open", "blink_l"].iter().map(|s| s.to_string()).collect();
        let w = check_morphs(&blank, &dir, "0", &both).unwrap().unwrap();
        assert!(w.contains("blink_l is empty") && !w.contains("jaw_open"), "{w}");
        assert!(check_morphs(&blank, &dir, "0", &BTreeSet::from(["jaw_open".to_string()])).unwrap().is_none());
        // a lipsync run reports it too
        std::fs::write(dir.join("scene.json"), serde_json::to_string(&scene).unwrap()).unwrap();
        let spec = Spec { fps: Some(24.0), first: 1, scene: Some("scene.json".into()), names: None, map: None, lang: None, blink: false, seed: 0, perform: false, head_bone: None,
            lines: vec![Clip { object: json!("face"), text: Some("Hello there".into()), ..Default::default() }] };
        let (_, report) = run_spec(&spec, &dir).unwrap();
        assert!(report["warnings"][0].as_str().unwrap().contains("viseme_aa"), "{report}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn perform_moves_head_and_brows_and_blinks_in_pauses() {
        let dir = std::env::temp_dir().join(format!("lampiao_lipsync_perform_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let sr = 24000;
        write_wav(&dir.join("v.wav"), sr, &signal(sr, &[(0.2, 0), (1.2, 1), (0.6, 0), (1.2, 1), (0.6, 0), (1.2, 1), (0.3, 0)]));
        std::fs::write(dir.join("scene.json"), r#"{"objects": [{"kind": "cube", "name": "head", "rot": [0, 0, 1.0]}]}"#).unwrap();
        let mut spec = Spec { fps: Some(24.0), first: 1, scene: Some("scene.json".into()), names: None, map: None, lang: Some("en".into()), blink: true, seed: 5, perform: true, head_bone: None,
            lines: vec![Clip { object: json!("head"), audio: Some("v.wav".into()), text: Some("I went out to the sea. The water was calm. We sailed all day.".into()), ..Default::default() }] };
        let (lines, report) = run_spec(&spec, &dir).unwrap();
        let mut rot = Vec::new();
        let mut brow: f64 = 0.0;
        for l in &lines {
            if let Some(r) = l["set"]["0"]["rot"].as_array() {
                rot.push([0, 1, 2].map(|i| r[i].as_f64().unwrap()));
            }
            brow = brow.max(l["set"]["0"]["morph"]["brow_raise"].as_f64().unwrap_or(0.0));
        }
        assert!(rot.len() > 20, "the head moves");
        // around the scene's base rotation, a few degrees at most
        assert!(rot.iter().all(|r| r[0].abs() < 0.1 && r[1].abs() < 0.1 && (r[2] - 1.0).abs() < 0.1), "{rot:?}");
        assert!(rot.iter().any(|r| r[0] > 0.03), "a nod on a stressed word");
        assert!(brow > 0.3, "brows go up on stressed words");
        // the cube has no shape keys: reported
        assert!(report["warnings"][0].as_str().unwrap().contains("not a GLB"));
        // blinks prefer the pauses
        let pauses = [(1.4f32, 2.0f32), (3.2, 3.8)];
        let times = blink_times(5, 0.0, 5.0, &pauses);
        assert!(!times.is_empty() && times.iter().any(|t| pauses.iter().any(|p| (t - (p.0 + 0.05)).abs() < 1e-4)), "{times:?}");
        // a head bone instead of the object
        spec.head_bone = Some("head.x".into());
        let (lines, _) = run_spec(&spec, &dir).unwrap();
        assert!(lines.iter().any(|l| l["set"]["0"]["bones"]["head.x"]["rot"].is_array()));
        assert!(lines.iter().all(|l| l["set"]["0"].get("rot").is_none()));
        // ...and it refuses to overwrite a rotation the frames already animate
        spec.head_bone = None;
        let (track, _) = run_spec(&spec, &dir).unwrap();
        let existing = vec![json!({"f": 1, "set": {"0": {"rot": [0, 0, 2]}}})];
        assert!(merge(existing, track).unwrap_err().to_string().contains("rot"));
        // a non-numeric base rotation needs a head bone
        std::fs::write(dir.join("scene.json"), r#"{"objects": [{"kind": "cube", "name": "head", "rot": ["=rad(90)", 0, 0]}]}"#).unwrap();
        assert!(run_spec(&spec, &dir).unwrap_err().to_string().contains("--head-bone"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn bilabial_onset_closes_the_mouth() {
        let syls = vec![syl(&[(Vis::A, 1.0)], Onset::Open, 1.0), syl(&[(Vis::A, 1.0)], Onset::Bilabial, 1.0)];
        let track = Track { syls, segs: vec![Seg { t0: 0.0, t1: 0.3, syl: 0, head: true }, Seg { t0: 0.3, t1: 0.6, syl: 1, head: true }], audio: None, synth: true };
        let (_, mid) = track.eval(0.15);
        let (_, at_b) = track.eval(0.3);
        assert!(mid > 0.5 && at_b < 0.05, "mid {mid} at the m/b/p {at_b}");
    }

    #[test]
    fn text_only_and_names() {
        let spec = Spec { fps: Some(30.0), first: 1, scene: None, names: Some("vrm".into()), map: None, lang: None, blink: false, seed: 0, perform: false, head_bone: None, lines: vec![Clip { object: json!("0"), text: Some("Ol\u{e1} mundo".into()), ..Default::default() }] }; // pt-ok
        let (lines, report) = run_spec(&spec, Path::new(".")).unwrap();
        assert_eq!(report["lines"][0]["mode"], "text");
        assert_eq!(report["lines"][0]["lang"], "pt");
        let keys: std::collections::BTreeSet<String> = lines.iter().flat_map(|l| l["set"]["0"]["morph"].as_object().map(|m| m.keys().cloned().collect::<Vec<_>>()).unwrap_or_default()).collect();
        assert!(keys.contains("aa") && !keys.contains("jaw_open"));
        assert!(Names::preset("nope").is_err());
        let scene = json!({"objects": [{"name": "floor"}, {"name": "lia"}]});
        assert_eq!(resolve_object(&json!("lia"), Some(&scene)).unwrap(), "1");
        assert!(resolve_object(&json!("kai"), Some(&scene)).unwrap_err().to_string().contains("lia"));
        assert!(resolve_object(&json!("lia"), None).is_err());
    }

    #[test]
    fn known_word_starts_place_each_word() {
        let text = "Bom dia, Maria. Pode entrar.";
        let lang = Lang::Pt;
        let cl = clauses(text, lang);
        let syls: Vec<Syl> = cl.iter().flatten().cloned().collect();
        let counts: Vec<usize> = word_list(text, lang).iter().map(|(_, n)| *n).collect();
        assert_eq!(counts.len(), 5);
        let starts = [0.20, 0.52, 1.00, 2.40, 2.75];
        let islands = [(0.15, 1.60), (2.35, 3.40)];
        let segs = align_words(&syls, &counts, &starts, &islands);
        assert_eq!(segs.len(), syls.len());
        // every word opens on its own start time
        let mut at = 0;
        for (n, t) in counts.iter().zip(starts) {
            assert!((segs.iter().find(|s| s.syl == at).unwrap().t0 - t).abs() < 1e-6);
            at += n;
        }
        // "Maria" stops at the end of its island: the mouth rests in the pause before "Pode"
        let maria_end = segs.iter().filter(|s| s.syl < counts[..3].iter().sum::<usize>()).map(|s| s.t1).fold(0.0f32, f32::max);
        assert!(maria_end <= 1.60 + 1e-6, "{maria_end}");
    }

    #[test]
    fn word_starts_must_match_the_text() {
        let clip = Clip { object: json!("face"), text: Some("Hello there".into()), words: Some(vec![0.1]), ..Default::default() };
        let err = run_clip(&clip, "face".into(), 24.0, 1, &Names::preset("autorig").unwrap(), Path::new(".")).err().expect("mismatch must fail");
        assert!(err.to_string().contains("1 start times"), "{err}");
        assert_eq!(parse_words("[0.1, {\"t\": 0.5}]").unwrap(), vec![0.1, 0.5]);
    }
}