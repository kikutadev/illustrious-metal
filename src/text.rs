// Plain-text CLIP byte BPE and dual encoders; no Python/ML runtime.
use crate::gpu::{Precision, Tensor};
use crate::model::Model;
use crate::prompt;
use crate::util::size;
use anyhow::{bail, ensure, Context, Result};
use half::f16;
use regex::Regex;
use std::collections::HashMap;
use std::fs;
use std::rc::Rc;
pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    ranks: HashMap<(String, String), usize>,
    byte_chars: [char; 256],
    pattern: Regex,
}
impl Tokenizer {
    pub fn new(dir: &str) -> Result<Self> {
        let vocab = serde_json::from_slice(&fs::read(format!("{dir}/vocab.json"))?)?;
        let merges = fs::read_to_string(format!("{dir}/merges.txt"))?;
        let ranks = merges
            .lines()
            .skip(1)
            .filter_map(|s| {
                let mut t = s.split_whitespace();
                Some((t.next()?.into(), t.next()?.into()))
            })
            .enumerate()
            .map(|(i, k)| (k, i))
            .collect();
        let mut byte_chars = ['\0'; 256];
        let mut n = 0;
        for b in 0..256 {
            let direct =
                (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
            byte_chars[b] = char::from_u32(if direct {
                b as u32
            } else {
                let x = 256 + n;
                n += 1;
                x
            })
            .unwrap();
        }
        Ok(Self {
            vocab,
            ranks,
            byte_chars,
            pattern: Regex::new(
                r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|\p{L}+|\p{N}|[^\s\p{L}\p{N}]+",
            )?,
        })
    }
    fn token_groups(&self, text: &str) -> Result<Vec<Vec<u32>>> {
        let mut groups = Vec::new();
        let text = text.to_lowercase();
        for m in self.pattern.find_iter(&text) {
            let s = m.as_str();
            if s == "<|startoftext|>" || s == "<|endoftext|>" {
                bail!("literal special tokens not supported");
            }
            let mut w: Vec<String> = s
                .as_bytes()
                .iter()
                .map(|b| self.byte_chars[*b as usize].to_string())
                .collect();
            w.last_mut().unwrap().push_str("</w>");
            while w.len() > 1 {
                let best = w
                    .windows(2)
                    .filter_map(|a| {
                        self.ranks
                            .get(&(a[0].clone(), a[1].clone()))
                            .map(|r| (*r, a[0].clone(), a[1].clone()))
                    })
                    .min_by_key(|x| x.0);
                let Some((_, a, b)) = best else { break };
                let mut merged = Vec::new();
                let mut i = 0;
                while i < w.len() {
                    if i + 1 < w.len() && w[i] == a && w[i + 1] == b {
                        merged.push(format!("{a}{b}"));
                        i += 2;
                    } else {
                        merged.push(w[i].clone());
                        i += 1;
                    }
                }
                w = merged;
            }
            let mut ids = Vec::with_capacity(w.len());
            for token in w {
                ids.push(
                    *self
                        .vocab
                        .get(&token)
                        .with_context(|| format!("unknown BPE token {token}"))?,
                );
            }
            groups.push(ids);
        }
        Ok(groups)
    }
    fn weighted_chunks(&self, text: &str) -> Result<Vec<Vec<(u32, f32)>>> {
        let mut chunks = PromptChunks::default();
        // A line containing only BREAK starts a fresh CLIP frame. Do not
        // confuse an ordinary word or a literal artist alias with syntax.
        for section in split_prompt_sections(text) {
            let mut any = false;
            for segment in prompt::segments(&section)? {
                for group in self.token_groups(&segment.text)? {
                    any = true;
                    chunks.push_group(&group, segment.weight)?;
                }
            }
            if !any && !section.trim().is_empty() {
                bail!("empty prompt section");
            }
            chunks.finish_section()?;
        }
        if chunks.frames.is_empty() {
            chunks.frames.push(Vec::new());
        }
        Ok(chunks.frames)
    }
    fn frame(tokens: &[u32], pad: u32) -> Vec<u32> {
        assert!(tokens.len() <= 75);
        let mut ids = Vec::with_capacity(77);
        ids.push(49406);
        ids.extend_from_slice(tokens);
        ids.push(49407);
        ids.resize(77, pad);
        ids
    }
}
// Keep lexical BPE groups together at a frame boundary where possible.
const FRAME_TOKENS: usize = 75;
const MAX_FRAMES: usize = 8;
type WeightedToken = (u32, f32);

fn split_prompt_sections(text: &str) -> Vec<String> {
    let mut sections = vec![String::new()];
    for line in text.lines() {
        if line.trim() == "BREAK" {
            sections.push(String::new());
        } else {
            let last = sections.last_mut().unwrap();
            if !last.is_empty() {
                last.push(' ');
            }
            last.push_str(line);
        }
    }
    sections
}

#[derive(Default)]
struct PromptChunks {
    frames: Vec<Vec<WeightedToken>>,
    current: Vec<WeightedToken>,
}
impl PromptChunks {
    fn finish_section(&mut self) -> Result<()> {
        if !self.current.is_empty() {
            ensure!(
                self.frames.len() < MAX_FRAMES,
                "prompt exceeds 8 CLIP frames"
            );
            self.frames.push(std::mem::take(&mut self.current));
        }
        Ok(())
    }
    fn push_group(&mut self, group: &[u32], weight: f32) -> Result<()> {
        if group.len() <= FRAME_TOKENS && self.current.len() + group.len() > FRAME_TOKENS {
            self.finish_section()?;
        }
        for &id in group {
            if self.current.len() == FRAME_TOKENS {
                self.finish_section()?;
            }
            self.current.push((id, weight));
        }
        Ok(())
    }
}
pub struct Conditions {
    pub context: Vec<f32>,
    pub pooled: Vec<f32>,
    pub ids_l: Vec<u32>,
    pub ids_g: Vec<u32>,
}
// One exact prompt pair per batch. CPU-owned conditions, no GPU tensor lifetime.
#[derive(Clone)]
pub(super) struct EncodedConditions {
    pub pos: Rc<Conditions>,
    pub neg: Option<Rc<Conditions>>,
    pub chunks: usize,
}
#[derive(Default)]
pub(super) struct ConditionCache {
    last: Option<(String, String, Option<String>, EncodedConditions)>,
}
impl ConditionCache {
    pub fn get(
        &self,
        tokenizer: &str,
        prompt: &str,
        negative: Option<&str>,
    ) -> Option<EncodedConditions> {
        self.last
            .as_ref()
            .filter(|(t, p, n, _)| t == tokenizer && p == prompt && n.as_deref() == negative)
            .map(|(_, _, _, c)| c.clone())
    }
    pub fn put(
        &mut self,
        tokenizer: &str,
        prompt: &str,
        negative: Option<&str>,
        conditions: EncodedConditions,
    ) {
        self.last = Some((
            tokenizer.into(),
            prompt.into(),
            negative.map(str::to_owned),
            conditions,
        ));
    }
}
impl EncodedConditions {
    pub(crate) fn from_files(positive: &str, negative: &str) -> Result<Self> {
        fn load(path: &str) -> Result<Rc<Conditions>> {
            let bytes = fs::metadata(path)?.len();
            ensure!(
                bytes >= ((77 * 2048 + 1280) * 4) as u64
                    && bytes <= ((MAX_FRAMES * 77 * 2048 + 1280) * 4) as u64
                    && bytes % 4 == 0,
                "external conditioning file size"
            );
            let mut context = crate::util::raw(path)?;
            ensure!(
                context.len() > 1280
                    && (context.len() - 1280) % (77 * 2048) == 0
                    && context.iter().all(|v| v.is_finite()),
                "external conditioning shape/finite"
            );
            let pooled = context.split_off(context.len() - 1280);
            Ok(Rc::new(Conditions {
                context,
                pooled,
                ids_l: vec![],
                ids_g: vec![],
            }))
        }
        let pos = load(positive)?;
        let neg = load(negative)?;
        let chunks = pos.context.len().max(neg.context.len()) / (77 * 2048);
        Ok(Self {
            pos,
            neg: Some(neg),
            chunks,
        })
    }
    pub fn encode(
        model: &Model,
        tok: &Tokenizer,
        prompt: &str,
        negative: Option<&str>,
    ) -> Result<Self> {
        let positive = tok.weighted_chunks(prompt)?;
        let negative = negative.map(|n| tok.weighted_chunks(n)).transpose()?;
        let chunks = positive.len().max(negative.as_ref().map_or(1, |n| n.len()));
        let pos = Rc::new(model.text_padded(&positive, chunks)?);
        let neg = negative
            .as_ref()
            .map(|n| model.text_padded(n, chunks).map(Rc::new))
            .transpose()?;
        Ok(Self { pos, neg, chunks })
    }
}
impl Model<'_> {
    fn embed(&self, ids: &[u32], token: &str, pos: &str, d: usize) -> Result<Tensor> {
        let a = self.weights.matrix(token, d)?;
        let b = self.weights.exact(pos, &[77, d])?;
        ensure!(
            ids.len() <= 77 && ids.iter().all(|&id| (id as usize) < a.shape()[0]),
            "CLIP token id outside embedding table"
        );
        let read = |data: &[u8], i: usize| {
            f16::from_bits(u16::from_le_bytes([data[2 * i], data[2 * i + 1]])).to_f32()
        };
        let mut x = vec![0.; ids.len() * d];
        for (r, id) in ids.iter().enumerate() {
            for c in 0..d {
                x[r * d + c] = read(a.data(), *id as usize * d + c) + read(b.data(), r * d + c);
            }
        }
        self.from_vec(&x, 1, ids.len(), d)
    }
    fn activate_clip(&self, x: &Tensor, quick: bool) -> Result<()> {
        self.g.run(|cmd| {
            self.g.encode(
                cmd,
                "clip_act",
                &[x.buffer()],
                &[x.n() as u32, quick as u32],
                size(x.n(), 1),
                256,
                false,
            )
        })
    }

    pub fn text(&self, tok: &Tokenizer, prompt: &str) -> Result<Conditions> {
        let tokens = tok.weighted_chunks(prompt)?;
        self.text_padded(&tokens, tokens.len())
    }
    // Each 75-token segment gets its own BOS/EOS and positional embeddings.
    // Cross-attention receives all segments; SDXL pooled conditioning uses the first.
    fn text_padded(&self, tokens: &[Vec<WeightedToken>], chunks: usize) -> Result<Conditions> {
        ensure!(
            (1..=MAX_FRAMES).contains(&chunks)
                && tokens.len() <= chunks
                && tokens.iter().all(|t| t.len() <= FRAME_TOKENS),
            "CLIP chunk count"
        );
        let mut result = Conditions {
            context: Vec::with_capacity(chunks * 77 * 2048),
            pooled: Vec::new(),
            ids_l: Vec::new(),
            ids_g: Vec::new(),
        };
        let empty = if tokens.iter().flatten().any(|&(_, w)| w != 1.0) {
            Some(
                self.text_chunk(Tokenizer::frame(&[], 49407), Tokenizer::frame(&[], 0))?
                    .context,
            )
        } else {
            None
        };
        for i in 0..chunks {
            let frame = tokens.get(i).map(Vec::as_slice).unwrap_or(&[]);
            let ids: Vec<_> = frame.iter().map(|&(id, _)| id).collect();
            let l = Tokenizer::frame(&ids, 49407);
            let g = Tokenizer::frame(&ids, 0);
            let mut c = self.text_chunk(l, g)?;
            if let Some(empty) = &empty {
                let mut weights = [1.0; 77];
                for (i, &(_, w)) in frame.iter().enumerate() {
                    weights[i + 1] = w;
                }
                prompt::weight_context(&mut c.context, empty, &weights, 2048)?;
            }
            result.context.extend(c.context);
            result.ids_l.extend(c.ids_l);
            result.ids_g.extend(c.ids_g);
            if i == 0 {
                result.pooled = c.pooled;
            }
        }
        Ok(result)
    }
    fn text_chunk(&self, ids_l: Vec<u32>, ids_g: Vec<u32>) -> Result<Conditions> {
        let p = "conditioner.embedders.0.transformer.text_model";
        let x = self.embed(
            &ids_l,
            &format!("{p}.embeddings.token_embedding.weight"),
            &format!("{p}.embeddings.position_embedding.weight"),
            768,
        )?;
        for i in 0..11 {
            let p = format!("{p}.encoder.layers.{i}");
            let z = self.ln(&x, &format!("{p}.layer_norm1"))?;
            let q = self.linear(&z, &format!("{p}.self_attn.q_proj"))?;
            let k = self.linear(&z, &format!("{p}.self_attn.k_proj"))?;
            let v = self.linear(&z, &format!("{p}.self_attn.v_proj"))?;
            let y = self.attend(&q, &k, &v, true, true)?;
            drop((z, q, k, v));
            let a = self.linear(&y, &format!("{p}.self_attn.out_proj"))?;
            self.add(&x, &a)?;
            drop((a, y));
            let z = self.ln(&x, &format!("{p}.layer_norm2"))?;
            let y = self.linear(&z, &format!("{p}.mlp.fc1"))?;
            drop(z);
            self.activate_clip(&y, true)?;
            let a = self.linear(&y, &format!("{p}.mlp.fc2"))?;
            self.add(&x, &a)?;
        }
        let l = self.g.read_tensor(&x)?;
        drop(x);
        let p = "conditioner.embedders.1.model";
        let x = self.embed(
            &ids_g,
            &format!("{p}.token_embedding.weight"),
            &format!("{p}.positional_embedding"),
            1280,
        )?;
        let mut penultimate = Vec::new();
        for i in 0..32 {
            let p = format!("{p}.transformer.resblocks.{i}");
            let z = self.ln(&x, &format!("{p}.ln_1"))?;
            let y = self.linear(&z, &format!("{p}.attn.in_proj"))?;
            drop(z);
            let make = || self.g.activation(x.h, x.w, x.c, Precision::F32);
            let q = make()?;
            let k = make()?;
            let v = make()?;
            self.g.run(|cmd| {
                self.g.encode(
                    cmd,
                    "split_qkv",
                    &[y.buffer(), q.buffer(), k.buffer(), v.buffer()],
                    &[77, 1280],
                    size(x.n(), 1),
                    256,
                    false,
                )
            })?;
            drop(y);
            let y = self.attend(&q, &k, &v, true, true)?;
            drop((q, k, v));
            let a = self.linear(&y, &format!("{p}.attn.out_proj"))?;
            self.add(&x, &a)?;
            drop((a, y));
            let z = self.ln(&x, &format!("{p}.ln_2"))?;
            let y = self.linear(&z, &format!("{p}.mlp.c_fc"))?;
            drop(z);
            self.activate_clip(&y, false)?;
            let a = self.linear(&y, &format!("{p}.mlp.c_proj"))?;
            self.add(&x, &a)?;
            if i == 30 {
                penultimate = self.g.read_tensor(&x)?;
            }
        }
        let x = self.ln(&x, &format!("{p}.ln_final"))?;
        let g = self.g.read_tensor(&x)?;
        let eos = ids_g.iter().position(|&a| a == 49407).unwrap();
        let w = self
            .weights
            .exact(&format!("{p}.text_projection"), &[1280, 1280])?;
        let mut pooled = vec![0f32; 1280];
        for i in 0..1280 {
            for j in 0..1280 {
                let off = (i * 1280 + j) * 2;
                pooled[j] += g[eos * 1280 + i]
                    * f16::from_bits(u16::from_le_bytes([w.data()[off], w.data()[off + 1]]))
                        .to_f32();
            }
        }
        let mut context = Vec::with_capacity(77 * 2048);
        for i in 0..77 {
            context.extend_from_slice(&l[i * 768..(i + 1) * 768]);
            context.extend_from_slice(&penultimate[i * 1280..(i + 1) * 1280]);
        }
        ensure!(
            context.iter().chain(pooled.iter()).all(|x| x.is_finite()),
            "nonfinite text"
        );
        Ok(Conditions {
            context,
            pooled,
            ids_l,
            ids_g,
        })
    }
}

#[cfg(test)]
mod chunk_tests {
    use super::*;
    #[test]
    fn external_conditioning_validates_shape_and_finiteness() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let pos = dir.path().join("pos.f32");
        let neg = dir.path().join("neg.f32");
        let p = pos.to_str().unwrap();
        let n = neg.to_str().unwrap();
        let mut v = vec![1f32; 77 * 2048 + 1280];
        v[77 * 2048] = 2.;
        fs::write(&pos, crate::util::bytes(&v))?;
        let mut nv = vec![3f32; 154 * 2048 + 1280];
        fs::write(&neg, crate::util::bytes(&nv))?;
        let c = EncodedConditions::from_files(p, n)?;
        assert_eq!(c.pos.context.len(), 77 * 2048);
        assert_eq!(c.pos.pooled[0], 2.);
        assert_eq!(c.neg.unwrap().context.len(), 154 * 2048);
        assert_eq!(c.chunks, 2);
        nv[0] = f32::NAN;
        fs::write(&neg, crate::util::bytes(&nv))?;
        assert!(EncodedConditions::from_files(p, n).is_err());
        fs::write(&neg, crate::util::bytes(&v[..v.len() - 1]))?;
        assert!(EncodedConditions::from_files(p, n).is_err());
        Ok(())
    }
    #[test]
    fn condition_cache_matches_exact_text_and_guidance() {
        let mut cache = ConditionCache::default();
        let pos = Rc::new(Conditions {
            context: vec![1.],
            pooled: vec![2.],
            ids_l: vec![],
            ids_g: vec![],
        });
        let encoded = EncodedConditions {
            pos: pos.clone(),
            neg: None,
            chunks: 1,
        };
        cache.put("tok", "one", None, encoded.clone());
        assert!(Rc::ptr_eq(
            &cache.get("tok", "one", None).unwrap().pos,
            &pos
        ));
        assert!(cache.get("tok", "one", Some("")).is_none());
        assert!(cache.get("tok", "two", None).is_none());
        assert!(cache.get("other", "one", None).is_none());
        cache.put("tok", "two", Some("negative"), encoded);
        assert!(cache.get("tok", "one", None).is_none());
        assert!(cache.get("tok", "two", Some("negative")).is_some());
    }
    #[test]
    fn frame_preserves_lexical_groups() -> Result<()> {
        let mut p = PromptChunks::default();
        p.push_group(&[1; 74], 1.)?;
        p.push_group(&[2, 3], 1.5)?;
        p.finish_section()?;
        assert_eq!(p.frames[0].len(), 74);
        assert_eq!(p.frames[1], vec![(2, 1.5), (3, 1.5)]);
        Ok(())
    }
    #[test]
    fn frame_long_group_and_limit() -> Result<()> {
        let mut p = PromptChunks::default();
        p.push_group(&[1; 76], 1.)?;
        p.finish_section()?;
        assert_eq!(
            p.frames.iter().map(Vec::len).collect::<Vec<_>>(),
            vec![75, 1]
        );
        for _ in 2..MAX_FRAMES {
            p.push_group(&[2], 1.)?;
            p.finish_section()?;
        }
        p.push_group(&[3], 1.)?;
        assert!(p.finish_section().is_err());
        Ok(())
    }
    #[test]
    fn explicit_break_line_only() {
        assert_eq!(
            split_prompt_sections("silver hair\nBREAK\nink (medium)"),
            vec!["silver hair", "ink (medium)"]
        );
        assert_eq!(
            split_prompt_sections("break time, BREAK fast"),
            vec!["break time, BREAK fast"]
        );
    }
    #[test]
    fn frame_75() {
        let v = vec![42; 75];
        let ids = Tokenizer::frame(&v, 0);
        assert_eq!(ids.len(), 77);
        assert_eq!(ids[0], 49406);
        assert_eq!(ids[76], 49407);
        let empty = Tokenizer::frame(&[], 0);
        assert_eq!(empty[1], 49407);
        assert_eq!(empty[2], 0);
        let empty_l = Tokenizer::frame(&[], 49407);
        assert_eq!(empty_l[76], 49407);
    }
}
