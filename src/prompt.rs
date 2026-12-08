//! Explicit prompt emphasis, independent of tokenization and GPU execution.
//! Bare parentheses stay literal (e.g. watercolor (medium), artist (alias)).
use anyhow::{ensure, Result};

#[derive(Debug, PartialEq)]
pub(crate) struct Segment {
    pub text: String,
    pub weight: f32,
}

fn append(out: &mut Vec<Segment>, text: &str, weight: f32) {
    if text.is_empty() {
        return;
    }
    if let Some(last) = out.last_mut() {
        if last.weight == weight {
            last.text.push_str(text);
            return;
        }
    }
    out.push(Segment {
        text: text.into(),
        weight,
    });
}

// Find a matching close and the last colon at this nesting level.
// Escaped parentheses/colons are not syntax.
fn group(s: &str, open: usize) -> Option<(usize, Option<usize>)> {
    let (mut depth, mut colon, mut escaped) = (0usize, None, false);
    for (offset, c) in s[open..].char_indices() {
        let i = open + offset;
        if escaped {
            escaped = false;
            continue;
        }
        match c {
            '\\' => escaped = true,
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some((i, colon));
                }
            }
            ':' if depth == 1 => colon = Some(i),
            _ => {}
        }
    }
    None
}

fn parse(s: &str, weight: f32, depth: usize, out: &mut Vec<Segment>) -> Result<()> {
    ensure!(depth <= 32, "prompt nesting exceeds 32");
    let mut i = 0;
    while i < s.len() {
        let c = s[i..].chars().next().unwrap();
        let next = i + c.len_utf8();
        if c == '\\' && next < s.len() {
            let n = s[next..].chars().next().unwrap();
            if matches!(n, '(' | ')' | ':' | '\\') {
                append(out, &s[next..next + n.len_utf8()], weight);
                i = next + n.len_utf8();
                continue;
            }
        }
        if c == '(' {
            if let Some((end, colon)) = group(s, i) {
                if let Some(colon) = colon {
                    let suffix = s[colon + 1..end].trim();
                    if let Ok(w) = suffix.parse::<f32>() {
                        ensure!(
                            w.is_finite() && (0.0..=10.0).contains(&w),
                            "prompt weight must be finite and between 0 and 10"
                        );
                        let combined = weight * w;
                        ensure!(
                            (0.0..=10.0).contains(&combined),
                            "combined prompt weight exceeds 10"
                        );
                        ensure!(
                            !s[next..colon].trim().is_empty(),
                            "empty weighted prompt group"
                        );
                        parse(&s[next..colon], combined, depth + 1, out)?;
                        i = end + 1;
                        continue;
                    }
                }
            }
        }
        append(out, &s[i..next], weight);
        i = next;
    }
    Ok(())
}

pub(crate) fn segments(s: &str) -> Result<Vec<Segment>> {
    let mut out = Vec::new();
    parse(s, 1.0, 0, &mut out)?;
    Ok(out)
}

// Same empty-conditioned interpolation as ComfyUI's token weighting.
// Both SDXL streams are already concatenated per token here.
pub(crate) fn weight_context(
    context: &mut [f32],
    empty: &[f32],
    weights: &[f32],
    width: usize,
) -> Result<()> {
    ensure!(
        width > 0 && context.len() == empty.len() && context.len() == weights.len() * width,
        "invalid weighted context shape"
    );
    for ((row, baseline), &w) in context
        .chunks_exact_mut(width)
        .zip(empty.chunks_exact(width))
        .zip(weights)
    {
        if w == 1.0 {
            continue;
        }
        for (v, &e) in row.iter_mut().zip(baseline) {
            *v = (*v - e) * w + e;
        }
    }
    ensure!(
        context.iter().all(|x| x.is_finite()),
        "nonfinite weighted context"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn literal_tags_preserved() {
        let s = "watercolor (medium), ask (askzy), color: blue, 日本語";
        assert_eq!(
            segments(s).unwrap(),
            vec![Segment {
                text: s.into(),
                weight: 1.0
            }]
        );
    }
    #[test]
    fn explicit_nested_and_escape() {
        let s = segments(r"a, (ink (medium):1.5), ((red:0.5):2), \(literal:2\)").unwrap();
        assert_eq!(
            s,
            vec![
                Segment {
                    text: "a, ".into(),
                    weight: 1.0
                },
                Segment {
                    text: "ink (medium)".into(),
                    weight: 1.5
                },
                Segment {
                    text: ", red, (literal:2)".into(),
                    weight: 1.0
                },
            ]
        );
    }
    #[test]
    fn invalid_weights() {
        for s in [
            "(x:NaN)",
            "(x:inf)",
            "(x:-1)",
            "(x:11)",
            "((x:5):3)",
            "(:2)",
        ] {
            assert!(segments(s).is_err(), "{s}");
        }
    }
    #[test]
    fn interpolation() {
        let mut z = [3., 4., 5., 6., 7., 8.];
        weight_context(&mut z, &[1., 2., 1., 2., 1., 2.], &[0., 1., 2.], 2).unwrap();
        assert_eq!(z, [1., 2., 5., 6., 13., 14.]);
    }
}
