//! The subset of Go's text/template that Ollama's chat templates use, to render a model's
//! template exactly as Ollama does: text and actions with trim markers (`{{-`, `-}}`), `if` /
//! `else if` / `else`, `range` (with `$i, $v :=`), variable declarations and assignments,
//! fields (`.A.B`, `$.A`, `$v.A`), literals, parentheses, and the builtins `eq ne lt le gt ge
//! and or not len slice index`. Values come from JSON; maps and lists print as JSON (Ollama's
//! types print themselves so).
use serde_json::Value;

type Result<T> = std::result::Result<T, &'static str>;

#[derive(Debug, Clone)]
enum Expr {
    /// `.`, `.A.B`, `$`, `$.A`, `$v`, `$v.A`: (variable or None for dot, fields).
    Field(Option<String>, Vec<String>),
    Str(String),
    Num(i64),
    Bool(bool),
    Call(String, Vec<Expr>),
}

#[derive(Debug, Clone)]
enum Node {
    Text(String),
    Print(Expr),
    /// (`:=` or `=`), names, value.
    Set(Vec<String>, Expr),
    If(Vec<(Expr, Vec<Node>)>, Vec<Node>),
    Range(Vec<String>, Expr, Vec<Node>, Vec<Node>),
}

/// A parsed template.
pub struct Template {
    nodes: Vec<Node>,
}

enum Tok {
    Text(String),
    Action(String),
}

fn lex(src: &str) -> Result<Vec<Tok>> {
    let mut out = Vec::new();
    let mut rest = src;
    let mut trim_next = false;
    while let Some(i) = rest.find("{{") {
        let mut text = &rest[..i];
        if trim_next {
            text = text.trim_start();
        }
        let after = &rest[i + 2..];
        let trim_left = after.starts_with("- ") || after.starts_with("-\n") || after.starts_with("-\t");
        let j = after.find("}}").ok_or("template_invalid")?;
        let mut body = &after[..j];
        if trim_left {
            text = text.trim_end();
            body = &body[1..];
        }
        trim_next = body.ends_with(" -") || body.ends_with("\n-") || body.ends_with("\t-");
        if trim_next {
            body = &body[..body.len() - 1];
        }
        if !text.is_empty() {
            out.push(Tok::Text(text.to_string()));
        }
        let body = body.trim();
        if !(body.starts_with("/*") && body.ends_with("*/")) {
            out.push(Tok::Action(body.to_string()));
        }
        rest = &after[j + 2..];
    }
    let text = if trim_next { rest.trim_start() } else { rest };
    if !text.is_empty() {
        out.push(Tok::Text(text.to_string()));
    }
    Ok(out)
}

/// Words of an action: strings stay whole (with their quotes), parentheses separate.
fn words(s: &str) -> Result<Vec<String>> {
    let mut out = Vec::new();
    let cs: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        if c.is_whitespace() {
            i += 1;
        } else if c == '(' || c == ')' {
            out.push(c.to_string());
            i += 1;
        } else if c == '"' || c == '`' {
            let q = c;
            let mut w = String::from(q);
            i += 1;
            while i < cs.len() && cs[i] != q {
                if q == '"' && cs[i] == '\\' && i + 1 < cs.len() {
                    w.push(cs[i]);
                    i += 1;
                }
                w.push(cs[i]);
                i += 1;
            }
            if i >= cs.len() {
                return Err("template_invalid");
            }
            w.push(q);
            out.push(w);
            i += 1;
        } else {
            let mut w = String::new();
            while i < cs.len() && !cs[i].is_whitespace() && cs[i] != '(' && cs[i] != ')' {
                w.push(cs[i]);
                i += 1;
            }
            out.push(w);
        }
    }
    Ok(out)
}

fn unquote(w: &str) -> String {
    if w.starts_with('`') {
        return w[1..w.len() - 1].to_string();
    }
    let inner = &w[1..w.len() - 1];
    let mut out = String::new();
    let mut it = inner.chars();
    while let Some(c) = it.next() {
        if c == '\\' {
            match it.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some(o) => out.push(o),
                None => {}
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn operand(w: &str) -> Result<Expr> {
    if w.starts_with('"') || w.starts_with('`') {
        return Ok(Expr::Str(unquote(w)));
    }
    if w == "true" || w == "false" {
        return Ok(Expr::Bool(w == "true"));
    }
    if let Ok(n) = w.parse::<i64>() {
        return Ok(Expr::Num(n));
    }
    if w == "." {
        return Ok(Expr::Field(None, vec![]));
    }
    if let Some(rest) = w.strip_prefix('.') {
        return Ok(Expr::Field(None, rest.split('.').map(str::to_string).collect()));
    }
    if w.starts_with('$') {
        let mut parts = w.split('.');
        let var = parts.next().unwrap_or("$").to_string();
        return Ok(Expr::Field(Some(var), parts.filter(|p| !p.is_empty()).map(str::to_string).collect()));
    }
    Err("template_invalid")
}

/// A command from words: `f a b ...` or a single operand.
fn expr(ws: &[String]) -> Result<Expr> {
    let mut items: Vec<Expr> = Vec::new();
    let mut names: Vec<Option<String>> = Vec::new();
    let mut i = 0;
    while i < ws.len() {
        if ws[i] == "(" {
            let mut depth = 0;
            let mut j = i;
            loop {
                if ws[j] == "(" {
                    depth += 1;
                } else if ws[j] == ")" {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                j += 1;
                if j >= ws.len() {
                    return Err("template_invalid");
                }
            }
            items.push(expr(&ws[i + 1..j])?);
            names.push(None);
            i = j + 1;
        } else {
            let w = &ws[i];
            let is_fn = !w.starts_with('.') && !w.starts_with('$') && !w.starts_with('"') && !w.starts_with('`') && w.parse::<i64>().is_err() && w != "true" && w != "false";
            if is_fn {
                items.push(Expr::Str(String::new()));
                names.push(Some(w.clone()));
            } else {
                items.push(operand(w)?);
                names.push(None);
            }
            i += 1;
        }
    }
    match names.first() {
        Some(Some(f)) => Ok(Expr::Call(f.clone(), items.into_iter().skip(1).collect())),
        _ if items.len() == 1 => Ok(items.remove(0)),
        _ => Err("template_invalid"),
    }
}

impl Template {
    pub fn parse(src: &str) -> Result<Self> {
        let toks = lex(src)?;
        let mut pos = 0;
        let (nodes, end) = block(&toks, &mut pos)?;
        if end.is_some() {
            return Err("template_invalid");
        }
        Ok(Self { nodes })
    }

    /// Renders with `data` as dot.
    pub fn render(&self, data: &Value) -> Result<String> {
        let mut out = String::new();
        let mut vars = vec![("$".to_string(), data.clone())];
        exec(&self.nodes, data, &mut vars, &mut out)?;
        Ok(out)
    }
}

/// Nodes until an `end` / `else` (returned) or the end of input.
fn block(toks: &[Tok], pos: &mut usize) -> Result<(Vec<Node>, Option<String>)> {
    let mut nodes = Vec::new();
    while *pos < toks.len() {
        let t = &toks[*pos];
        *pos += 1;
        match t {
            Tok::Text(s) => nodes.push(Node::Text(s.clone())),
            Tok::Action(a) => {
                let ws = words(a)?;
                let first = ws.first().map(String::as_str).unwrap_or("");
                match first {
                    "end" => return Ok((nodes, Some("end".into()))),
                    "else" => return Ok((nodes, Some(a.clone()))),
                    "if" => {
                        let mut arms = Vec::new();
                        let mut cond = expr(&ws[1..])?;
                        let mut otherwise = Vec::new();
                        loop {
                            let (body, end) = block(toks, pos)?;
                            let end = end.ok_or("template_invalid")?;
                            arms.push((cond, body));
                            if end == "end" {
                                break;
                            }
                            let ew = words(&end)?;
                            if ew.get(1).map(String::as_str) == Some("if") {
                                cond = expr(&ew[2..])?;
                                continue;
                            }
                            let (body, end2) = block(toks, pos)?;
                            if end2.as_deref() != Some("end") {
                                return Err("template_invalid");
                            }
                            otherwise = body;
                            break;
                        }
                        nodes.push(Node::If(arms, otherwise));
                    }
                    "range" => {
                        // range [$a[, $b] :=] pipeline
                        let rest = &ws[1..];
                        let (names, e) = match rest.iter().position(|w| w == ":=") {
                            Some(k) => (rest[..k].iter().map(|w| w.trim_end_matches(',').to_string()).filter(|w| !w.is_empty() && w != ",").collect(), expr(&rest[k + 1..])?),
                            None => (Vec::new(), expr(rest)?),
                        };
                        let (body, end) = block(toks, pos)?;
                        let mut otherwise = Vec::new();
                        match end.as_deref() {
                            Some("end") => {}
                            Some(_) => {
                                let (b2, e2) = block(toks, pos)?;
                                if e2.as_deref() != Some("end") {
                                    return Err("template_invalid");
                                }
                                otherwise = b2;
                            }
                            None => return Err("template_invalid"),
                        }
                        nodes.push(Node::Range(names, e, body, otherwise));
                    }
                    _ => {
                        if ws.len() >= 3 && ws[0].starts_with('$') && (ws[1] == ":=" || ws[1] == "=") {
                            nodes.push(Node::Set(vec![ws[0].clone()], expr(&ws[2..])?));
                        } else {
                            nodes.push(Node::Print(expr(&ws)?));
                        }
                    }
                }
            }
        }
    }
    Ok((nodes, None))
}

fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn print(v: &Value, out: &mut String) {
    match v {
        Value::Null => {}
        Value::String(s) => out.push_str(s),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        other => out.push_str(&go_json(other)),
    }
}

/// JSON as Go's encoding/json writes it: compact, `<`, `>` and `&` escaped.
pub fn go_json(v: &Value) -> String {
    serde_json::to_string(v).unwrap_or_default().replace('<', "\\u003c").replace('>', "\\u003e").replace('&', "\\u0026")
}

fn lookup(vars: &[(String, Value)], name: &str) -> Result<Value> {
    vars.iter().rev().find(|(n, _)| n == name).map(|(_, v)| v.clone()).ok_or("template_invalid")
}

fn eval(e: &Expr, dot: &Value, vars: &[(String, Value)]) -> Result<Value> {
    Ok(match e {
        Expr::Str(s) => Value::String(s.clone()),
        Expr::Num(n) => Value::from(*n),
        Expr::Bool(b) => Value::Bool(*b),
        Expr::Field(var, path) => {
            let mut v = match var {
                None => dot.clone(),
                Some(name) => lookup(vars, name)?,
            };
            for f in path {
                v = v.get(f).cloned().unwrap_or(Value::Null);
            }
            v
        }
        Expr::Call(f, args) => {
            // and / or evaluate lazily.
            if f == "and" || f == "or" {
                let mut last = Value::Null;
                for a in args {
                    last = eval(a, dot, vars)?;
                    if truthy(&last) != (f == "and") {
                        return Ok(last);
                    }
                }
                return Ok(last);
            }
            let a: Vec<Value> = args.iter().map(|x| eval(x, dot, vars)).collect::<Result<_>>()?;
            let num = |v: &Value| v.as_f64();
            let cmp = |x: &Value, y: &Value| -> Option<std::cmp::Ordering> {
                match (x, y) {
                    (Value::String(p), Value::String(q)) => Some(p.cmp(q)),
                    _ => num(x)?.partial_cmp(&num(y)?),
                }
            };
            match f.as_str() {
                "not" => Value::Bool(!truthy(a.first().ok_or("template_invalid")?)),
                "eq" => {
                    let x = a.first().ok_or("template_invalid")?;
                    Value::Bool(a[1..].iter().any(|y| y == x || (num(x).is_some() && num(x) == num(y))))
                }
                "ne" => Value::Bool(a.first() != a.get(1)),
                "lt" | "le" | "gt" | "ge" => {
                    let o = cmp(a.first().ok_or("template_invalid")?, a.get(1).ok_or("template_invalid")?).ok_or("template_invalid")?;
                    Value::Bool(match f.as_str() {
                        "lt" => o.is_lt(),
                        "le" => o.is_le(),
                        "gt" => o.is_gt(),
                        _ => o.is_ge(),
                    })
                }
                "len" => Value::from(match a.first() {
                    Some(Value::Array(x)) => x.len(),
                    Some(Value::String(s)) => s.len(),
                    Some(Value::Object(o)) => o.len(),
                    _ => 0,
                }),
                "slice" => {
                    let from = a.get(1).and_then(Value::as_u64).unwrap_or(0) as usize;
                    match a.first() {
                        Some(Value::Array(x)) => {
                            let to = a.get(2).and_then(Value::as_u64).map(|v| v as usize).unwrap_or(x.len());
                            Value::Array(x.get(from..to).ok_or("template_invalid")?.to_vec())
                        }
                        Some(Value::String(s)) => {
                            let to = a.get(2).and_then(Value::as_u64).map(|v| v as usize).unwrap_or(s.len());
                            Value::String(s.get(from..to).ok_or("template_invalid")?.to_string())
                        }
                        _ => return Err("template_invalid"),
                    }
                }
                "index" => {
                    let mut v = a.first().cloned().unwrap_or(Value::Null);
                    for k in &a[1..] {
                        v = match (&v, k) {
                            (Value::Array(x), _) => x.get(k.as_u64().unwrap_or(u64::MAX) as usize).cloned().unwrap_or(Value::Null),
                            (Value::Object(o), Value::String(s)) => o.get(s).cloned().unwrap_or(Value::Null),
                            _ => Value::Null,
                        };
                    }
                    v
                }
                _ => return Err("template_function_unsupported"),
            }
        }
    })
}

fn exec(nodes: &[Node], dot: &Value, vars: &mut Vec<(String, Value)>, out: &mut String) -> Result<()> {
    let mark = vars.len();
    for n in nodes {
        match n {
            Node::Text(s) => out.push_str(s),
            Node::Print(e) => print(&eval(e, dot, vars)?, out),
            Node::Set(names, e) => {
                let v = eval(e, dot, vars)?;
                if let Some(slot) = vars[mark..].iter_mut().rev().find(|(n, _)| *n == names[0]) {
                    slot.1 = v;
                } else {
                    vars.push((names[0].clone(), v));
                }
            }
            Node::If(arms, otherwise) => {
                let mut done = false;
                for (c, body) in arms {
                    if truthy(&eval(c, dot, vars)?) {
                        exec(body, dot, vars, out)?;
                        done = true;
                        break;
                    }
                }
                if !done {
                    exec(otherwise, dot, vars, out)?;
                }
            }
            Node::Range(names, e, body, otherwise) => {
                let items: Vec<(Value, Value)> = match eval(e, dot, vars)? {
                    Value::Array(x) => x.into_iter().enumerate().map(|(i, v)| (Value::from(i), v)).collect(),
                    Value::Object(o) => o.into_iter().map(|(k, v)| (Value::String(k), v)).collect(),
                    Value::Null => Vec::new(),
                    _ => return Err("template_invalid"),
                };
                if items.is_empty() {
                    exec(otherwise, dot, vars, out)?;
                }
                for (k, v) in items {
                    let m = vars.len();
                    match names.len() {
                        1 => vars.push((names[0].clone(), v.clone())),
                        2 => {
                            vars.push((names[0].clone(), k));
                            vars.push((names[1].clone(), v.clone()));
                        }
                        _ => {}
                    }
                    exec(body, &v, vars, out)?;
                    vars.truncate(m);
                }
            }
        }
    }
    vars.truncate(mark);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn trims_conditions_ranges_and_variables() {
        let t = Template::parse("A {{- if .X }} x{{ else }} y{{ end -}} \n B{{ range $i, $m := .L }}{{ $last := eq (len (slice $.L $i)) 1 }}[{{ $i }}:{{ $m.n }}{{ if $last }}!{{ end }}]{{ end }}").unwrap();
        assert_eq!(t.render(&json!({"X": true, "L": [{"n": "a"}, {"n": "b"}]})).unwrap(), "A xB[0:a][1:b!]");
        assert_eq!(t.render(&json!({"X": "", "L": []})).unwrap(), "A yB");
    }

    #[test]
    fn prints_maps_as_go_json() {
        let t = Template::parse("{{ .A }}").unwrap();
        assert_eq!(t.render(&json!({"A": {"k": "<b>"}})).unwrap(), "{\"k\":\"\\u003cb\\u003e\"}");
    }
}
