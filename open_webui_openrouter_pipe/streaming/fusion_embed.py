from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

_FUSION_TEMPLATE_HTML = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OpenRouter Fusion — live</title>
<style>

:root{
  color-scheme:light;
  --surface:        rgba(255,255,255,0.66);
  --surface-2:      rgba(255,255,255,0.92);
  --sunken:         rgba(15,23,42,0.035);
  --sunken-2:       rgba(15,23,42,0.05);
  --text:           #1e293b;
  --text-dim:       #475569;
  --text-muted:     #64748b;
  --text-faint:     #94a3b8;
  --border:         rgba(15,23,42,0.10);
  --border-light:   rgba(15,23,42,0.06);
  --accent:         #6d5ef0;   
  --accent-2:       #8b7bff;
  --accent-soft:    rgba(109,94,240,0.10);
  --accent-line:    rgba(109,94,240,0.30);
  --code-bg:        rgba(15,23,42,0.05);
  --code-text:      #334155;
  --table-head:     rgba(15,23,42,0.04);
  --shadow:         0 1px 2px rgba(15,23,42,0.04), 0 8px 30px -12px rgba(15,23,42,0.12);
  --shadow-sm:      0 1px 2px rgba(15,23,42,0.05);
  
  --m-gemini:#2f7df6; --m-deepseek:#0fae9e; --m-kimi:#e0871a; --m-judge:#6d5ef0;
  --m-gemini-soft:rgba(47,125,246,0.12); --m-deepseek-soft:rgba(15,174,158,0.12);
  --m-kimi-soft:rgba(224,135,26,0.12);   --m-judge-soft:rgba(109,94,240,0.12);
  
  --c1:#2f7df6; --c2:#0fae9e; --c3:#e0871a; --c4:#d6438a; --c5:#7c5cf0; --c6:#0d9488; --c7:#c2410c; --c8:#4f7d2e;
  
  --evidence:#c2410c; --evidence-soft:rgba(234,88,12,0.10); --evidence-line:rgba(234,88,12,0.28);
}
:root.dark{
  color-scheme:dark;
  --surface:        rgba(255,255,255,0.035);
  --surface-2:      rgba(255,255,255,0.05);
  --sunken:         rgba(0,0,0,0.18);
  --sunken-2:       rgba(255,255,255,0.04);
  --text:           #e7ecf3;
  --text-dim:       #aab4c4;
  --text-muted:     #818ea3;
  --text-faint:     #5a6678;
  --border:         rgba(255,255,255,0.10);
  --border-light:   rgba(255,255,255,0.055);
  --accent:         #8b7bff;
  --accent-2:       #a99bff;
  --accent-soft:    rgba(139,123,255,0.16);
  --accent-line:    rgba(139,123,255,0.40);
  --code-bg:        rgba(255,255,255,0.06);
  --code-text:      #cdd6e3;
  --table-head:     rgba(255,255,255,0.05);
  --shadow:         0 1px 2px rgba(0,0,0,0.3), 0 12px 36px -14px rgba(0,0,0,0.6);
  --shadow-sm:      0 1px 2px rgba(0,0,0,0.35);
  --m-gemini:#6ba6ff; --m-deepseek:#3fd6c6; --m-kimi:#f3b34d; --m-judge:#a99bff;
  --m-gemini-soft:rgba(107,166,255,0.16); --m-deepseek-soft:rgba(63,214,198,0.15);
  --m-kimi-soft:rgba(243,179,77,0.15);    --m-judge-soft:rgba(169,155,255,0.16);
  --c1:#6ba6ff; --c2:#3fd6c6; --c3:#f3b34d; --c4:#f472b6; --c5:#a99bff; --c6:#2dd4bf; --c7:#fb923c; --c8:#86c34a;
  --evidence:#fb923c; --evidence-soft:rgba(251,146,60,0.13); --evidence-line:rgba(251,146,60,0.34);
}

*{box-sizing:border-box;}
html,body{background:transparent;margin:0;padding:0;overflow:hidden;}

body{
  color:var(--text);
  font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;
  font-size:14px;line-height:1.55;
  -webkit-font-smoothing:antialiased;
  padding:14px;
}
.mono{font-family:ui-monospace,'SF Mono','JetBrains Mono','Cascadia Code',Menlo,Consolas,monospace;}

.fusion{
  width:100%;margin:0 auto;   
  background:var(--surface);
  border:1px solid var(--border);
  border-radius:16px;
  box-shadow:var(--shadow);
  overflow:hidden;
  backdrop-filter:blur(6px);
}

.hd{display:flex;align-items:center;gap:12px;padding:14px 18px;border-bottom:1px solid var(--border-light);}
.brand{display:flex;align-items:center;gap:9px;min-width:0;}
.brand-mark{
  width:26px;height:26px;border-radius:8px;flex:none;position:relative;
  background:linear-gradient(135deg,var(--accent),var(--accent-2));
  box-shadow:0 2px 8px -2px var(--accent-line);
}
.brand-mark::before,.brand-mark::after{content:'';position:absolute;border-radius:50%;}
.brand-mark::before{inset:6px;border:1.5px solid rgba(255,255,255,0.9);}
.brand-mark::after{width:5px;height:5px;background:#fff;top:10.5px;left:10.5px;}
.brand-txt{display:flex;flex-direction:column;line-height:1.15;min-width:0;}
.brand-txt b{font-size:13.5px;font-weight:650;letter-spacing:-0.01em;}
.brand-txt span{font-size:11px;color:var(--text-faint);}
.hd-spacer{flex:1;}
.status{
  display:flex;align-items:center;gap:7px;padding:5px 11px;border-radius:999px;
  background:var(--sunken);border:1px solid var(--border-light);
  font-size:11.5px;font-weight:600;letter-spacing:.02em;color:var(--text-dim);white-space:nowrap;
}
.live-dot{width:7px;height:7px;border-radius:50%;background:#22c55e;flex:none;
  box-shadow:0 0 0 0 rgba(34,197,94,.5);animation:pulse-dot 1.8s ease-in-out infinite;}
.status[data-state="done"] .live-dot{background:var(--accent);animation:none;}
.status[data-state="error"] .live-dot{background:#ef4444;animation:none;}
@keyframes pulse-dot{0%,100%{opacity:1;box-shadow:0 0 0 0 rgba(34,197,94,.45);}50%{opacity:.45;box-shadow:0 0 0 4px rgba(34,197,94,0);}}
.elapsed{font-size:11.5px;color:var(--text-muted);white-space:nowrap;}

.ctl{display:inline-flex;align-items:center;gap:6px;padding:5px 10px;border-radius:999px;
  background:var(--sunken);border:1px solid var(--border-light);cursor:pointer;
  font:600 11.5px/1 inherit;letter-spacing:.02em;color:var(--text-dim);white-space:nowrap;
  transition:border-color .2s,color .2s,background .2s;}
.ctl:hover{border-color:var(--accent-line);color:var(--accent);}
.ctl svg{width:13px;height:13px;}
.ctl-dot{width:7px;height:7px;border-radius:50%;background:var(--text-faint);flex:none;transition:background .2s;}
.ctl.on .ctl-dot{background:#22c55e;}
.ctl.on{color:var(--accent);border-color:var(--accent-line);}
.ctl .i-done{display:none;}
.ctl.copied{color:#16a34a;border-color:rgba(34,197,94,.45);}
.ctl.copied .i-copy{display:none;} .ctl.copied .i-done{display:inline;}

.copy-btn{flex:none;display:inline-flex;align-items:center;justify-content:center;width:26px;height:26px;
  border-radius:7px;border:1px solid var(--border-light);background:var(--surface-2);color:var(--text-muted);
  cursor:pointer;transition:border-color .2s,color .2s;margin-left:6px;}
.copy-btn:hover{border-color:var(--accent-line);color:var(--accent);}
.copy-btn svg{width:13px;height:13px;}
.copy-btn .i-done{display:none;color:#16a34a;}
.copy-btn.copied{border-color:rgba(34,197,94,.45);color:#16a34a;}
.copy-btn.copied .i-copy{display:none;} .copy-btn.copied .i-done{display:inline;}

.rail{display:flex;align-items:stretch;gap:0;padding:12px 18px 14px;border-bottom:1px solid var(--border-light);}
.step{flex:1;display:flex;flex-direction:column;gap:6px;position:relative;min-width:0;}
.step-top{display:flex;align-items:center;gap:0;}
.step-node{width:15px;height:15px;border-radius:50%;flex:none;position:relative;z-index:1;
  background:var(--sunken-2);border:2px solid var(--border);transition:all .35s ease;}
.step-line{flex:1;height:2px;background:var(--border);transition:background .4s ease;}
.step:last-child .step-line{display:none;}
.step-lbl{font-size:10.5px;font-weight:600;letter-spacing:.02em;color:var(--text-faint);transition:color .3s;}
.step-sub{font-size:9.5px;color:var(--text-faint);opacity:.85;height:12px;}
.step.done .step-node{background:var(--accent);border-color:var(--accent);}
.step.done .step-line{background:var(--accent-line);}
.step.done .step-lbl{color:var(--text-dim);}
.step.active .step-node{border-color:var(--accent);background:var(--surface-2);
  box-shadow:0 0 0 4px var(--accent-soft);animation:node-pulse 1.6s ease-in-out infinite;}
.step.active .step-lbl{color:var(--accent);}
@keyframes node-pulse{0%,100%{box-shadow:0 0 0 3px var(--accent-soft);}50%{box-shadow:0 0 0 7px rgba(109,94,240,0);}}

.body{padding:8px 18px 18px;}
.sec{margin-top:18px;}
.sec.hidden{display:none;}
.sec-h{display:flex;align-items:center;gap:9px;margin:0 0 11px;}
.sec-h .ttl{font-size:11px;font-weight:700;letter-spacing:.07em;text-transform:uppercase;color:var(--text-muted);}
.sec-h .ic{width:16px;height:16px;flex:none;color:var(--text-muted);}
.chip-count{font-size:10.5px;font-weight:700;color:var(--accent);background:var(--accent-soft);
  border-radius:999px;padding:1px 8px;line-height:1.6;}
.sec-h .rule{flex:1;height:1px;background:var(--border-light);}

.reveal{animation:reveal .45s cubic-bezier(.22,.61,.36,1);}
@keyframes reveal{from{opacity:0;transform:translateY(7px);}to{opacity:1;transform:none;}}

.preamble{display:flex;gap:10px;align-items:flex-start;padding:11px 13px;border-radius:12px;
  background:var(--sunken);border:1px solid var(--border-light);color:var(--text-dim);font-size:13px;}
.preamble .q{width:18px;height:18px;flex:none;color:var(--text-faint);margin-top:1px;}

.roster{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px;}
.mcard{background:var(--surface-2);border:1px solid var(--border-light);border-radius:13px;padding:12px 13px;
  box-shadow:var(--shadow-sm);transition:border-color .3s,transform .3s;display:flex;flex-direction:column;gap:9px;}
.mcard.answered{cursor:pointer;}
.mcard.answered:hover{border-color:var(--accent-line);}
.mrow{display:flex;align-items:center;gap:10px;}
.avatar{width:30px;height:30px;border-radius:9px;flex:none;display:flex;align-items:center;justify-content:center;
  font-weight:700;font-size:13px;color:#fff;letter-spacing:-.02em;}
.mname{display:flex;flex-direction:column;line-height:1.2;min-width:0;flex:1;}
.mname b{font-size:13px;font-weight:620;letter-spacing:-.01em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.mname span{font-size:10.5px;color:var(--text-faint);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.mstate{display:flex;align-items:center;gap:6px;font-size:11px;font-weight:600;color:var(--text-muted);}
.thinking-dots{display:inline-flex;gap:3px;}
.thinking-dots i{width:4px;height:4px;border-radius:50%;background:currentColor;animation:td 1.2s ease-in-out infinite;}
.thinking-dots i:nth-child(2){animation-delay:.18s;}
.thinking-dots i:nth-child(3){animation-delay:.36s;}
@keyframes td{0%,60%,100%{opacity:.3;transform:translateY(0);}30%{opacity:1;transform:translateY(-2px);}}
.mstate.ready{color:#16a34a;}
:root.dark .mstate.ready{color:#4ade80;}
.mstate .check{width:13px;height:13px;}
.mstate-toggle{margin-left:auto;font-size:11px;color:var(--text-faint);display:flex;align-items:center;gap:3px;}
.mstate-toggle .chev{width:13px;height:13px;transition:transform .25s;}
.mcard.open .mstate-toggle .chev{transform:rotate(180deg);}
.bar-wrap{height:3px;border-radius:3px;background:var(--sunken-2);overflow:hidden;}
.bar{height:100%;width:35%;border-radius:3px;animation:indet 1.5s ease-in-out infinite;}
@keyframes indet{0%{margin-left:-35%;}100%{margin-left:100%;}}
.mbody{display:none;border-top:1px solid var(--border-light);margin-top:2px;padding-top:11px;}
.mcard.open .mbody{display:block;animation:reveal .35s ease;}
.ticker{flex:1;min-width:0;overflow:hidden;white-space:nowrap;font-weight:500;}
.tick-words{flex:none;white-space:nowrap;color:var(--text-faint);font-weight:500;}
.think-row{display:none;align-items:center;gap:6px;margin-top:2px;font-size:11px;color:var(--text-faint);}
.think-row.on{display:flex;}
.think-toggle{display:flex;align-items:center;gap:3px;cursor:pointer;}
.think-toggle .chev{width:13px;height:13px;transition:transform .25s;}
.mcard.thinking-open .think-toggle .chev{transform:rotate(180deg);}
.think-row .copy-btn{margin-left:auto;}
.tbody{display:none;border-top:1px dashed var(--border-light);margin-top:2px;padding-top:11px;}
.mcard.thinking-open .tbody{display:block;animation:reveal .35s ease;}
.tbody .tthink{font-size:12px;color:var(--text-muted);}
.tbody .tthink.raw{white-space:pre-wrap;overflow-wrap:break-word;}

.analysis{background:var(--surface-2);border:1px solid var(--border);border-radius:15px;
  padding:4px 16px 16px;box-shadow:var(--shadow-sm);}
.an-head{display:flex;align-items:center;gap:11px;padding:14px 2px 6px;}
.an-head .gem{width:30px;height:30px;border-radius:9px;flex:none;
  background:linear-gradient(135deg,var(--accent),var(--accent-2));display:flex;align-items:center;justify-content:center;
  box-shadow:0 3px 10px -3px var(--accent-line);}
.an-head .gem svg{width:17px;height:17px;color:#fff;}
.an-head .t{display:flex;flex-direction:column;line-height:1.2;}
.an-head .t b{font-size:14.5px;font-weight:680;letter-spacing:-.01em;}
.an-head .t span{font-size:11px;color:var(--text-muted);}
.an-judge{margin-left:auto;display:flex;align-items:center;gap:6px;font-size:11px;color:var(--text-dim);
  background:var(--m-judge-soft);border:1px solid var(--accent-line);border-radius:999px;padding:3px 10px;white-space:nowrap;}
.an-judge .av{width:16px;height:16px;border-radius:5px;background:var(--m-judge);color:#fff;display:flex;
  align-items:center;justify-content:center;font-size:9px;font-weight:700;}
.an-head{cursor:pointer;}
.an-toggle{display:flex;align-items:center;gap:3px;font-size:11px;color:var(--text-faint);}
.an-toggle .chev{width:13px;height:13px;transition:transform .25s;}
.analysis:not(.collapsed) .an-toggle .chev{transform:rotate(180deg);}
.analysis.collapsed > :not(.an-head){display:none;}

.an-sec{margin-top:16px;}
.an-sec-h{display:flex;align-items:center;gap:8px;margin-bottom:9px;}
.an-sec-h .ic{width:15px;height:15px;flex:none;}
.an-sec-h .lbl{font-size:11px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;color:var(--text-dim);}
.an-sec-h .n{font-size:10px;font-weight:700;color:var(--text-faint);background:var(--sunken-2);border-radius:999px;padding:1px 7px;}

.consensus{display:flex;flex-direction:column;gap:7px;}
.cons-item{display:flex;gap:10px;align-items:flex-start;padding:9px 12px;border-radius:10px;background:var(--sunken);font-size:13px;color:var(--text-dim);}
.cons-item .dot{width:16px;height:16px;flex:none;margin-top:1px;color:#16a34a;}
:root.dark .cons-item .dot{color:#4ade80;}

.contra{display:flex;flex-direction:column;gap:11px;}
.contra-card{border:1px solid var(--border-light);border-radius:12px;overflow:hidden;background:var(--surface);}
.contra-topic{display:flex;gap:8px;align-items:flex-start;padding:11px 13px;font-size:13px;font-weight:600;color:var(--text);
  background:var(--sunken);border-bottom:1px solid var(--border-light);}
.contra-topic .ic{width:15px;height:15px;flex:none;margin-top:1px;color:var(--text-muted);}
.stances{display:flex;flex-direction:column;}
.stance{display:flex;gap:11px;padding:10px 13px;border-bottom:1px solid var(--border-light);font-size:12.5px;color:var(--text-dim);align-items:flex-start;}
.stance:last-child{border-bottom:none;}
.mchip{display:inline-flex;align-items:center;gap:5px;flex:none;width:120px;font-size:11px;font-weight:600;color:var(--text);}
.mchip .av{width:18px;height:18px;border-radius:6px;flex:none;display:flex;align-items:center;justify-content:center;color:#fff;font-size:9.5px;font-weight:700;}
.mchip .nm{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.stance .txt{flex:1;}

.stance.evidence{background:var(--evidence-soft);}
.stance.evidence .mchip{color:var(--evidence);}
.stance.evidence .mchip .av{background:var(--evidence);}
.stance.evidence .txt{color:var(--text);display:flex;flex-direction:column;align-items:flex-start;gap:5px;}
.fc-tag{display:inline-flex;align-items:center;gap:4px;font-size:9.5px;font-weight:700;letter-spacing:.04em;
  color:var(--evidence);background:var(--surface-2);border:1px solid var(--evidence-line);border-radius:5px;padding:1px 6px;margin-bottom:5px;}
.fc-tag svg{width:11px;height:11px;}

.coverage{display:flex;flex-direction:column;gap:8px;}
.cov-item{display:flex;gap:11px;align-items:flex-start;padding:9px 12px;border-radius:10px;background:var(--sunken);font-size:12.5px;color:var(--text-dim);}
.cov-models{display:flex;gap:4px;flex:none;flex-wrap:wrap;min-width:46px;max-width:96px;}
.cov-av{width:19px;height:19px;border-radius:6px;display:flex;align-items:center;justify-content:center;color:#fff;font-size:9.5px;font-weight:700;}

.insights{display:flex;flex-direction:column;gap:8px;}
.ins-item{display:flex;gap:11px;align-items:flex-start;padding:10px 12px;border-radius:11px;background:var(--sunken);font-size:13px;color:var(--text-dim);}
.ins-item .mchip{width:118px;}

.blind{display:flex;flex-direction:column;gap:6px;}
.blind-item{display:flex;gap:10px;align-items:flex-start;padding:8px 12px;border-radius:10px;background:var(--sunken);font-size:12.5px;color:var(--text-muted);font-style:italic;}
.blind-item .ic{width:14px;height:14px;flex:none;margin-top:2px;color:var(--text-faint);}

.an-empty{font-size:12px;color:var(--text-faint);font-style:italic;padding:7px 2px;}

.final-wrap{background:var(--surface-2);border:1px solid var(--border);border-radius:15px;
  padding:16px 18px;box-shadow:var(--shadow-sm);}
.final-head{display:flex;align-items:center;gap:9px;margin-bottom:6px;}
.final-head .av{width:24px;height:24px;border-radius:7px;flex:none;background:var(--m-judge);color:#fff;
  display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:700;}
.final-head b{font-size:13px;font-weight:650;}
.final-head .sub{font-size:11px;color:var(--text-faint);}
.cursor::after{content:'';display:inline-block;width:2px;height:1.05em;background:var(--accent);
  margin-left:2px;vertical-align:-2px;animation:blink 1s steps(2) infinite;}
@keyframes blink{50%{opacity:0;}}

.md{font-size:13.5px;line-height:1.62;color:var(--text-dim);overflow-wrap:break-word;word-break:break-word;}
.md pre,.md table{overflow-wrap:normal;word-break:normal;}
.md > :first-child{margin-top:0;}
.md > :last-child{margin-bottom:0;}
.md h1{font-size:18px;font-weight:680;color:var(--text);margin:18px 0 9px;letter-spacing:-.01em;line-height:1.3;}
.md h2{font-size:15.5px;font-weight:660;color:var(--text);margin:17px 0 8px;letter-spacing:-.01em;}
.md h3{font-size:13.5px;font-weight:660;color:var(--text);margin:14px 0 6px;}
.md h4{font-size:12.5px;font-weight:660;color:var(--text-dim);margin:12px 0 5px;}
.md p{margin:8px 0;}
.md ul,.md ol{margin:8px 0;padding-left:21px;}
.md li{margin:3px 0;}
.md a{color:var(--accent);text-decoration:none;border-bottom:1px solid var(--accent-line);}
.md strong{color:var(--text);font-weight:660;}
.md code{font-family:ui-monospace,'SF Mono','JetBrains Mono',Menlo,monospace;font-size:.86em;
  background:var(--code-bg);color:var(--code-text);padding:1.5px 5px;border-radius:5px;}
.md pre{background:var(--code-bg);border:1px solid var(--border-light);border-radius:10px;padding:12px 13px;
  overflow-x:auto;margin:10px 0;}
.md pre code{background:none;padding:0;font-size:12px;line-height:1.55;color:var(--code-text);}
.md blockquote{margin:10px 0;padding:6px 13px;border-left:2.5px solid var(--accent-line);color:var(--text-muted);
  background:var(--sunken);border-radius:0 8px 8px 0;}
.md hr{border:none;border-top:1px solid var(--border-light);margin:14px 0;}
.md table{border-collapse:collapse;width:100%;margin:11px 0;font-size:12.5px;display:block;overflow-x:auto;}
.md th,.md td{border:1px solid var(--border-light);padding:7px 10px;text-align:left;vertical-align:top;}
.md th{background:var(--table-head);font-weight:640;color:var(--text);font-size:11.5px;letter-spacing:.01em;}
.md tr:nth-child(even) td{background:var(--sunken-2);}

.footer{margin-top:18px;padding-top:14px;border-top:1px solid var(--border-light);
  display:flex;flex-wrap:wrap;gap:8px 10px;align-items:center;}
.stat{display:flex;flex-direction:column;gap:1px;padding:8px 13px;border-radius:11px;background:var(--sunken);min-width:84px;}
.stat .k{font-size:9.5px;font-weight:700;letter-spacing:.05em;text-transform:uppercase;color:var(--text-faint);}
.stat .v{font-size:14px;font-weight:680;color:var(--text);letter-spacing:-.01em;}
.stat .v small{font-size:10px;font-weight:600;color:var(--text-muted);letter-spacing:0;}
.cost-note{flex:1;min-width:170px;font-size:11px;color:var(--text-faint);line-height:1.45;text-align:right;}
.cost-note b{color:var(--text-muted);font-weight:600;}

.loading{font-size:12px;color:var(--text-faint);padding:8px 2px;display:flex;align-items:center;gap:8px;}
.loading .spin{width:13px;height:13px;border:2px solid var(--border);border-top-color:var(--accent);border-radius:50%;animation:spin 0.7s linear infinite;}
@keyframes spin{to{transform:rotate(360deg);}}

.think-view{margin-top:12px;border:1px solid var(--border-light);border-radius:11px;background:var(--sunken);overflow:hidden;}
.tv-head{display:flex;align-items:center;gap:7px;padding:7px 12px;border-bottom:1px solid var(--border-light);
  font-size:10px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;color:var(--text-faint);}
.tv-expand{margin-left:auto;display:flex;align-items:center;gap:3px;cursor:pointer;text-transform:none;
  font-size:11px;font-weight:600;color:var(--text-faint);}
.tv-expand:hover{color:var(--accent);}
.tv-expand .chev{width:13px;height:13px;transition:transform .25s;}
.think-view.expanded .tv-expand .chev{transform:rotate(180deg);}
.tv-scroll{max-height:140px;overflow-y:auto;padding:9px 13px;}
.think-view.expanded .tv-scroll{max-height:none;}
.tv-scroll .md{font-size:12px;color:var(--text-muted);}
.think-block .think-row{margin-top:12px;}
.think-block.top .think-row{margin-top:10px;margin-bottom:12px;}
.think-block .tbody{display:none;}
.think-block.open .tbody{display:block;animation:reveal .35s ease;}
.think-block.open .think-toggle .chev{transform:rotate(180deg);}

@media (max-width:560px){
  body{padding:8px;}
  .fusion{border-radius:13px;}
  .hd{padding:11px 13px;gap:8px;}
  #copyAllBtn .ctl-lbl{display:none;}   
  .brand-txt span{display:none;}
  .rail{padding:10px 12px;}
  .step-lbl{font-size:9px;}
  .step-sub{display:none;}
  .body{padding:6px 13px 14px;}
  .roster{grid-template-columns:1fr;}
  .mchip{width:84px;}
  .cov-models{width:auto;}
  .stance{flex-direction:column;gap:5px;}
  .ins-item .mchip,.contra .mchip{width:auto;}
  .cost-note{text-align:left;}
}
@media (max-width:400px){
  .elapsed{display:none;}
  .step-lbl{font-size:0;}
  .step-lbl::first-letter{font-size:11px;}
}
</style>
<script>/*!
 * Socket.IO v4.8.3
 * (c) 2014-2025 Guillermo Rauch
 * Released under the MIT License.
 */
!function(t,n){"object"==typeof exports&&"undefined"!=typeof module?module.exports=n():"function"==typeof define&&define.amd?define(n):(t="undefined"!=typeof globalThis?globalThis:t||self).io=n()}(this,(function(){"use strict";function t(t,n){(null==n||n>t.length)&&(n=t.length);for(var i=0,r=Array(n);i<n;i++)r[i]=t[i];return r}function n(t,n){for(var i=0;i<n.length;i++){var r=n[i];r.enumerable=r.enumerable||!1,r.configurable=!0,"value"in r&&(r.writable=!0),Object.defineProperty(t,f(r.key),r)}}function i(t,i,r){return i&&n(t.prototype,i),r&&n(t,r),Object.defineProperty(t,"prototype",{writable:!1}),t}function r(n,i){var r="undefined"!=typeof Symbol&&n[Symbol.iterator]||n["@@iterator"];if(!r){if(Array.isArray(n)||(r=function(n,i){if(n){if("string"==typeof n)return t(n,i);var r={}.toString.call(n).slice(8,-1);return"Object"===r&&n.constructor&&(r=n.constructor.name),"Map"===r||"Set"===r?Array.from(n):"Arguments"===r||/^(?:Ui|I)nt(?:8|16|32)(?:Clamped)?Array$/.test(r)?t(n,i):void 0}}(n))||i&&n&&"number"==typeof n.length){r&&(n=r);var e=0,o=function(){};return{s:o,n:function(){return e>=n.length?{done:!0}:{done:!1,value:n[e++]}},e:function(t){throw t},f:o}}throw new TypeError("Invalid attempt to iterate non-iterable instance.\nIn order to be iterable, non-array objects must have a [Symbol.iterator]() method.")}var s,u=!0,h=!1;return{s:function(){r=r.call(n)},n:function(){var t=r.next();return u=t.done,t},e:function(t){h=!0,s=t},f:function(){try{u||null==r.return||r.return()}finally{if(h)throw s}}}}function e(){return e=Object.assign?Object.assign.bind():function(t){for(var n=1;n<arguments.length;n++){var i=arguments[n];for(var r in i)({}).hasOwnProperty.call(i,r)&&(t[r]=i[r])}return t},e.apply(null,arguments)}function o(t){return o=Object.setPrototypeOf?Object.getPrototypeOf.bind():function(t){return t.__proto__||Object.getPrototypeOf(t)},o(t)}function s(t,n){t.prototype=Object.create(n.prototype),t.prototype.constructor=t,h(t,n)}function u(){try{var t=!Boolean.prototype.valueOf.call(Reflect.construct(Boolean,[],(function(){})))}catch(t){}return(u=function(){return!!t})()}function h(t,n){return h=Object.setPrototypeOf?Object.setPrototypeOf.bind():function(t,n){return t.__proto__=n,t},h(t,n)}function f(t){var n=function(t,n){if("object"!=typeof t||!t)return t;var i=t[Symbol.toPrimitive];if(void 0!==i){var r=i.call(t,n||"default");if("object"!=typeof r)return r;throw new TypeError("@@toPrimitive must return a primitive value.")}return("string"===n?String:Number)(t)}(t,"string");return"symbol"==typeof n?n:n+""}function c(t){return c="function"==typeof Symbol&&"symbol"==typeof Symbol.iterator?function(t){return typeof t}:function(t){return t&&"function"==typeof Symbol&&t.constructor===Symbol&&t!==Symbol.prototype?"symbol":typeof t},c(t)}function a(t){var n="function"==typeof Map?new Map:void 0;return a=function(t){if(null===t||!function(t){try{return-1!==Function.toString.call(t).indexOf("[native code]")}catch(n){return"function"==typeof t}}(t))return t;if("function"!=typeof t)throw new TypeError("Super expression must either be null or a function");if(void 0!==n){if(n.has(t))return n.get(t);n.set(t,i)}function i(){return function(t,n,i){if(u())return Reflect.construct.apply(null,arguments);var r=[null];r.push.apply(r,n);var e=new(t.bind.apply(t,r));return i&&h(e,i.prototype),e}(t,arguments,o(this).constructor)}return i.prototype=Object.create(t.prototype,{constructor:{value:i,enumerable:!1,writable:!0,configurable:!0}}),h(i,t)},a(t)}var v=Object.create(null);v.open="0",v.close="1",v.ping="2",v.pong="3",v.message="4",v.upgrade="5",v.noop="6";var l=Object.create(null);Object.keys(v).forEach((function(t){l[v[t]]=t}));var p,d={type:"error",data:"parser error"},y="function"==typeof Blob||"undefined"!=typeof Blob&&"[object BlobConstructor]"===Object.prototype.toString.call(Blob),b="function"==typeof ArrayBuffer,w=function(t){return"function"==typeof ArrayBuffer.isView?ArrayBuffer.isView(t):t&&t.buffer instanceof ArrayBuffer},g=function(t,n,i){var r=t.type,e=t.data;return y&&e instanceof Blob?n?i(e):m(e,i):b&&(e instanceof ArrayBuffer||w(e))?n?i(e):m(new Blob([e]),i):i(v[r]+(e||""))},m=function(t,n){var i=new FileReader;return i.onload=function(){var t=i.result.split(",")[1];n("b"+(t||""))},i.readAsDataURL(t)};function k(t){return t instanceof Uint8Array?t:t instanceof ArrayBuffer?new Uint8Array(t):new Uint8Array(t.buffer,t.byteOffset,t.byteLength)}for(var A="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/",j="undefined"==typeof Uint8Array?[]:new Uint8Array(256),E=0;E<64;E++)j[A.charCodeAt(E)]=E;var O,B="function"==typeof ArrayBuffer,S=function(t,n){if("string"!=typeof t)return{type:"message",data:C(t,n)};var i=t.charAt(0);return"b"===i?{type:"message",data:N(t.substring(1),n)}:l[i]?t.length>1?{type:l[i],data:t.substring(1)}:{type:l[i]}:d},N=function(t,n){if(B){var i=function(t){var n,i,r,e,o,s=.75*t.length,u=t.length,h=0;"="===t[t.length-1]&&(s--,"="===t[t.length-2]&&s--);var f=new ArrayBuffer(s),c=new Uint8Array(f);for(n=0;n<u;n+=4)i=j[t.charCodeAt(n)],r=j[t.charCodeAt(n+1)],e=j[t.charCodeAt(n+2)],o=j[t.charCodeAt(n+3)],c[h++]=i<<2|r>>4,c[h++]=(15&r)<<4|e>>2,c[h++]=(3&e)<<6|63&o;return f}(t);return C(i,n)}return{base64:!0,data:t}},C=function(t,n){return"blob"===n?t instanceof Blob?t:new Blob([t]):t instanceof ArrayBuffer?t:t.buffer},T=String.fromCharCode(30);function U(){return new TransformStream({transform:function(t,n){!function(t,n){y&&t.data instanceof Blob?t.data.arrayBuffer().then(k).then(n):b&&(t.data instanceof ArrayBuffer||w(t.data))?n(k(t.data)):g(t,!1,(function(t){p||(p=new TextEncoder),n(p.encode(t))}))}(t,(function(i){var r,e=i.length;if(e<126)r=new Uint8Array(1),new DataView(r.buffer).setUint8(0,e);else if(e<65536){r=new Uint8Array(3);var o=new DataView(r.buffer);o.setUint8(0,126),o.setUint16(1,e)}else{r=new Uint8Array(9);var s=new DataView(r.buffer);s.setUint8(0,127),s.setBigUint64(1,BigInt(e))}t.data&&"string"!=typeof t.data&&(r[0]|=128),n.enqueue(r),n.enqueue(i)}))}})}function M(t){return t.reduce((function(t,n){return t+n.length}),0)}function x(t,n){if(t[0].length===n)return t.shift();for(var i=new Uint8Array(n),r=0,e=0;e<n;e++)i[e]=t[0][r++],r===t[0].length&&(t.shift(),r=0);return t.length&&r<t[0].length&&(t[0]=t[0].slice(r)),i}function I(t){if(t)return function(t){for(var n in I.prototype)t[n]=I.prototype[n];return t}(t)}I.prototype.on=I.prototype.addEventListener=function(t,n){return this.t=this.t||{},(this.t["$"+t]=this.t["$"+t]||[]).push(n),this},I.prototype.once=function(t,n){function i(){this.off(t,i),n.apply(this,arguments)}return i.fn=n,this.on(t,i),this},I.prototype.off=I.prototype.removeListener=I.prototype.removeAllListeners=I.prototype.removeEventListener=function(t,n){if(this.t=this.t||{},0==arguments.length)return this.t={},this;var i,r=this.t["$"+t];if(!r)return this;if(1==arguments.length)return delete this.t["$"+t],this;for(var e=0;e<r.length;e++)if((i=r[e])===n||i.fn===n){r.splice(e,1);break}return 0===r.length&&delete this.t["$"+t],this},I.prototype.emit=function(t){this.t=this.t||{};for(var n=new Array(arguments.length-1),i=this.t["$"+t],r=1;r<arguments.length;r++)n[r-1]=arguments[r];if(i){r=0;for(var e=(i=i.slice(0)).length;r<e;++r)i[r].apply(this,n)}return this},I.prototype.emitReserved=I.prototype.emit,I.prototype.listeners=function(t){return this.t=this.t||{},this.t["$"+t]||[]},I.prototype.hasListeners=function(t){return!!this.listeners(t).length};var R="function"==typeof Promise&&"function"==typeof Promise.resolve?function(t){return Promise.resolve().then(t)}:function(t,n){return n(t,0)},L="undefined"!=typeof self?self:"undefined"!=typeof window?window:Function("return this")();function _(t){for(var n=arguments.length,i=new Array(n>1?n-1:0),r=1;r<n;r++)i[r-1]=arguments[r];return i.reduce((function(n,i){return t.hasOwnProperty(i)&&(n[i]=t[i]),n}),{})}var D=L.setTimeout,P=L.clearTimeout;function $(t,n){n.useNativeTimers?(t.setTimeoutFn=D.bind(L),t.clearTimeoutFn=P.bind(L)):(t.setTimeoutFn=L.setTimeout.bind(L),t.clearTimeoutFn=L.clearTimeout.bind(L))}function F(){return Date.now().toString(36).substring(3)+Math.random().toString(36).substring(2,5)}var V=function(t){function n(n,i,r){var e;return(e=t.call(this,n)||this).description=i,e.context=r,e.type="TransportError",e}return s(n,t),n}(a(Error)),q=function(t){function n(n){var i;return(i=t.call(this)||this).writable=!1,$(i,n),i.opts=n,i.query=n.query,i.socket=n.socket,i.supportsBinary=!n.forceBase64,i}s(n,t);var i=n.prototype;return i.onError=function(n,i,r){return t.prototype.emitReserved.call(this,"error",new V(n,i,r)),this},i.open=function(){return this.readyState="opening",this.doOpen(),this},i.close=function(){return"opening"!==this.readyState&&"open"!==this.readyState||(this.doClose(),this.onClose()),this},i.send=function(t){"open"===this.readyState&&this.write(t)},i.onOpen=function(){this.readyState="open",this.writable=!0,t.prototype.emitReserved.call(this,"open")},i.onData=function(t){var n=S(t,this.socket.binaryType);this.onPacket(n)},i.onPacket=function(n){t.prototype.emitReserved.call(this,"packet",n)},i.onClose=function(n){this.readyState="closed",t.prototype.emitReserved.call(this,"close",n)},i.pause=function(t){},i.createUri=function(t){var n=arguments.length>1&&void 0!==arguments[1]?arguments[1]:{};return t+"://"+this.i()+this.o()+this.opts.path+this.u(n)},i.i=function(){var t=this.opts.hostname;return-1===t.indexOf(":")?t:"["+t+"]"},i.o=function(){return this.opts.port&&(this.opts.secure&&443!==Number(this.opts.port)||!this.opts.secure&&80!==Number(this.opts.port))?":"+this.opts.port:""},i.u=function(t){var n=function(t){var n="";for(var i in t)t.hasOwnProperty(i)&&(n.length&&(n+="&"),n+=encodeURIComponent(i)+"="+encodeURIComponent(t[i]));return n}(t);return n.length?"?"+n:""},n}(I),X=function(t){function n(){var n;return(n=t.apply(this,arguments)||this).h=!1,n}s(n,t);var r=n.prototype;return r.doOpen=function(){this.v()},r.pause=function(t){var n=this;this.readyState="pausing";var i=function(){n.readyState="paused",t()};if(this.h||!this.writable){var r=0;this.h&&(r++,this.once("pollComplete",(function(){--r||i()}))),this.writable||(r++,this.once("drain",(function(){--r||i()})))}else i()},r.v=function(){this.h=!0,this.doPoll(),this.emitReserved("poll")},r.onData=function(t){var n=this;(function(t,n){for(var i=t.split(T),r=[],e=0;e<i.length;e++){var o=S(i[e],n);if(r.push(o),"error"===o.type)break}return r})(t,this.socket.binaryType).forEach((function(t){if("opening"===n.readyState&&"open"===t.type&&n.onOpen(),"close"===t.type)return n.onClose({description:"transport closed by the server"}),!1;n.onPacket(t)})),"closed"!==this.readyState&&(this.h=!1,this.emitReserved("pollComplete"),"open"===this.readyState&&this.v())},r.doClose=function(){var t=this,n=function(){t.write([{type:"close"}])};"open"===this.readyState?n():this.once("open",n)},r.write=function(t){var n=this;this.writable=!1,function(t,n){var i=t.length,r=new Array(i),e=0;t.forEach((function(t,o){g(t,!1,(function(t){r[o]=t,++e===i&&n(r.join(T))}))}))}(t,(function(t){n.doWrite(t,(function(){n.writable=!0,n.emitReserved("drain")}))}))},r.uri=function(){var t=this.opts.secure?"https":"http",n=this.query||{};return!1!==this.opts.timestampRequests&&(n[this.opts.timestampParam]=F()),this.supportsBinary||n.sid||(n.b64=1),this.createUri(t,n)},i(n,[{key:"name",get:function(){return"polling"}}])}(q),H=!1;try{H="undefined"!=typeof XMLHttpRequest&&"withCredentials"in new XMLHttpRequest}catch(t){}var z=H;function J(){}var K=function(t){function n(n){var i;if(i=t.call(this,n)||this,"undefined"!=typeof location){var r="https:"===location.protocol,e=location.port;e||(e=r?"443":"80"),i.xd="undefined"!=typeof location&&n.hostname!==location.hostname||e!==n.port}return i}s(n,t);var i=n.prototype;return i.doWrite=function(t,n){var i=this,r=this.request({method:"POST",data:t});r.on("success",n),r.on("error",(function(t,n){i.onError("xhr post error",t,n)}))},i.doPoll=function(){var t=this,n=this.request();n.on("data",this.onData.bind(this)),n.on("error",(function(n,i){t.onError("xhr poll error",n,i)})),this.pollXhr=n},n}(X),Y=function(t){function n(n,i,r){var e;return(e=t.call(this)||this).createRequest=n,$(e,r),e.l=r,e.p=r.method||"GET",e.m=i,e.k=void 0!==r.data?r.data:null,e.A(),e}s(n,t);var i=n.prototype;return i.A=function(){var t,i=this,r=_(this.l,"agent","pfx","key","passphrase","cert","ca","ciphers","rejectUnauthorized","autoUnref");r.xdomain=!!this.l.xd;var e=this.j=this.createRequest(r);try{e.open(this.p,this.m,!0);try{if(this.l.extraHeaders)for(var o in e.setDisableHeaderCheck&&e.setDisableHeaderCheck(!0),this.l.extraHeaders)this.l.extraHeaders.hasOwnProperty(o)&&e.setRequestHeader(o,this.l.extraHeaders[o])}catch(t){}if("POST"===this.p)try{e.setRequestHeader("Content-type","text/plain;charset=UTF-8")}catch(t){}try{e.setRequestHeader("Accept","*/*")}catch(t){}null===(t=this.l.cookieJar)||void 0===t||t.addCookies(e),"withCredentials"in e&&(e.withCredentials=this.l.withCredentials),this.l.requestTimeout&&(e.timeout=this.l.requestTimeout),e.onreadystatechange=function(){var t;3===e.readyState&&(null===(t=i.l.cookieJar)||void 0===t||t.parseCookies(e.getResponseHeader("set-cookie"))),4===e.readyState&&(200===e.status||1223===e.status?i.O():i.setTimeoutFn((function(){i.B("number"==typeof e.status?e.status:0)}),0))},e.send(this.k)}catch(t){return void this.setTimeoutFn((function(){i.B(t)}),0)}"undefined"!=typeof document&&(this.S=n.requestsCount++,n.requests[this.S]=this)},i.B=function(t){this.emitReserved("error",t,this.j),this.N(!0)},i.N=function(t){if(void 0!==this.j&&null!==this.j){if(this.j.onreadystatechange=J,t)try{this.j.abort()}catch(t){}"undefined"!=typeof document&&delete n.requests[this.S],this.j=null}},i.O=function(){var t=this.j.responseText;null!==t&&(this.emitReserved("data",t),this.emitReserved("success"),this.N())},i.abort=function(){this.N()},n}(I);if(Y.requestsCount=0,Y.requests={},"undefined"!=typeof document)if("function"==typeof attachEvent)attachEvent("onunload",G);else if("function"==typeof addEventListener){addEventListener("onpagehide"in L?"pagehide":"unload",G,!1)}function G(){for(var t in Y.requests)Y.requests.hasOwnProperty(t)&&Y.requests[t].abort()}var Q,W=(Q=tt({xdomain:!1}))&&null!==Q.responseType,Z=function(t){function n(n){var i;i=t.call(this,n)||this;var r=n&&n.forceBase64;return i.supportsBinary=W&&!r,i}return s(n,t),n.prototype.request=function(){var t=arguments.length>0&&void 0!==arguments[0]?arguments[0]:{};return e(t,{xd:this.xd},this.opts),new Y(tt,this.uri(),t)},n}(K);function tt(t){var n=t.xdomain;try{if("undefined"!=typeof XMLHttpRequest&&(!n||z))return new XMLHttpRequest}catch(t){}if(!n)try{return new(L[["Active"].concat("Object").join("X")])("Microsoft.XMLHTTP")}catch(t){}}var nt="undefined"!=typeof navigator&&"string"==typeof navigator.product&&"reactnative"===navigator.product.toLowerCase(),it=function(t){function n(){return t.apply(this,arguments)||this}s(n,t);var r=n.prototype;return r.doOpen=function(){var t=this.uri(),n=this.opts.protocols,i=nt?{}:_(this.opts,"agent","perMessageDeflate","pfx","key","passphrase","cert","ca","ciphers","rejectUnauthorized","localAddress","protocolVersion","origin","maxPayload","family","checkServerIdentity");this.opts.extraHeaders&&(i.headers=this.opts.extraHeaders);try{this.ws=this.createSocket(t,n,i)}catch(t){return this.emitReserved("error",t)}this.ws.binaryType=this.socket.binaryType,this.addEventListeners()},r.addEventListeners=function(){var t=this;this.ws.onopen=function(){t.opts.autoUnref&&t.ws.C.unref(),t.onOpen()},this.ws.onclose=function(n){return t.onClose({description:"websocket connection closed",context:n})},this.ws.onmessage=function(n){return t.onData(n.data)},this.ws.onerror=function(n){return t.onError("websocket error",n)}},r.write=function(t){var n=this;this.writable=!1;for(var i=function(){var i=t[r],e=r===t.length-1;g(i,n.supportsBinary,(function(t){try{n.doWrite(i,t)}catch(t){}e&&R((function(){n.writable=!0,n.emitReserved("drain")}),n.setTimeoutFn)}))},r=0;r<t.length;r++)i()},r.doClose=function(){void 0!==this.ws&&(this.ws.onerror=function(){},this.ws.close(),this.ws=null)},r.uri=function(){var t=this.opts.secure?"wss":"ws",n=this.query||{};return this.opts.timestampRequests&&(n[this.opts.timestampParam]=F()),this.supportsBinary||(n.b64=1),this.createUri(t,n)},i(n,[{key:"name",get:function(){return"websocket"}}])}(q),rt=L.WebSocket||L.MozWebSocket,et=function(t){function n(){return t.apply(this,arguments)||this}s(n,t);var i=n.prototype;return i.createSocket=function(t,n,i){return nt?new rt(t,n,i):n?new rt(t,n):new rt(t)},i.doWrite=function(t,n){this.ws.send(n)},n}(it),ot=function(t){function n(){return t.apply(this,arguments)||this}s(n,t);var r=n.prototype;return r.doOpen=function(){var t=this;try{this.T=new WebTransport(this.createUri("https"),this.opts.transportOptions[this.name])}catch(t){return this.emitReserved("error",t)}this.T.closed.then((function(){t.onClose()})).catch((function(n){t.onError("webtransport error",n)})),this.T.ready.then((function(){t.T.createBidirectionalStream().then((function(n){var i=function(t,n){O||(O=new TextDecoder);var i=[],r=0,e=-1,o=!1;return new TransformStream({transform:function(s,u){for(i.push(s);;){if(0===r){if(M(i)<1)break;var h=x(i,1);o=!(128&~h[0]),e=127&h[0],r=e<126?3:126===e?1:2}else if(1===r){if(M(i)<2)break;var f=x(i,2);e=new DataView(f.buffer,f.byteOffset,f.length).getUint16(0),r=3}else if(2===r){if(M(i)<8)break;var c=x(i,8),a=new DataView(c.buffer,c.byteOffset,c.length),v=a.getUint32(0);if(v>Math.pow(2,21)-1){u.enqueue(d);break}e=v*Math.pow(2,32)+a.getUint32(4),r=3}else{if(M(i)<e)break;var l=x(i,e);u.enqueue(S(o?l:O.decode(l),n)),r=0}if(0===e||e>t){u.enqueue(d);break}}}})}(Number.MAX_SAFE_INTEGER,t.socket.binaryType),r=n.readable.pipeThrough(i).getReader(),e=U();e.readable.pipeTo(n.writable),t.U=e.writable.getWriter();!function n(){r.read().then((function(i){var r=i.done,e=i.value;r||(t.onPacket(e),n())})).catch((function(t){}))}();var o={type:"open"};t.query.sid&&(o.data='{"sid":"'.concat(t.query.sid,'"}')),t.U.write(o).then((function(){return t.onOpen()}))}))}))},r.write=function(t){var n=this;this.writable=!1;for(var i=function(){var i=t[r],e=r===t.length-1;n.U.write(i).then((function(){e&&R((function(){n.writable=!0,n.emitReserved("drain")}),n.setTimeoutFn)}))},r=0;r<t.length;r++)i()},r.doClose=function(){var t;null===(t=this.T)||void 0===t||t.close()},i(n,[{key:"name",get:function(){return"webtransport"}}])}(q),st={websocket:et,webtransport:ot,polling:Z},ut=/^(?:(?![^:@\/?#]+:[^:@\/]*@)(http|https|ws|wss):\/\/)?((?:(([^:@\/?#]*)(?::([^:@\/?#]*))?)?@)?((?:[a-f0-9]{0,4}:){2,7}[a-f0-9]{0,4}|[^:\/?#]*)(?::(\d*))?)(((\/(?:[^?#](?![^?#\/]*\.[^?#\/.]+(?:[?#]|$)))*\/?)?([^?#\/]*))(?:\?([^#]*))?(?:#(.*))?)/,ht=["source","protocol","authority","userInfo","user","password","host","port","relative","path","directory","file","query","anchor"];function ft(t){if(t.length>8e3)throw"URI too long";var n=t,i=t.indexOf("["),r=t.indexOf("]");-1!=i&&-1!=r&&(t=t.substring(0,i)+t.substring(i,r).replace(/:/g,";")+t.substring(r,t.length));for(var e,o,s=ut.exec(t||""),u={},h=14;h--;)u[ht[h]]=s[h]||"";return-1!=i&&-1!=r&&(u.source=n,u.host=u.host.substring(1,u.host.length-1).replace(/;/g,":"),u.authority=u.authority.replace("[","").replace("]","").replace(/;/g,":"),u.ipv6uri=!0),u.pathNames=function(t,n){var i=/\/{2,9}/g,r=n.replace(i,"/").split("/");"/"!=n.slice(0,1)&&0!==n.length||r.splice(0,1);"/"==n.slice(-1)&&r.splice(r.length-1,1);return r}(0,u.path),u.queryKey=(e=u.query,o={},e.replace(/(?:^|&)([^&=]*)=?([^&]*)/g,(function(t,n,i){n&&(o[n]=i)})),o),u}var ct="function"==typeof addEventListener&&"function"==typeof removeEventListener,at=[];ct&&addEventListener("offline",(function(){at.forEach((function(t){return t()}))}),!1);var vt=function(t){function n(n,i){var r;if((r=t.call(this)||this).binaryType="arraybuffer",r.writeBuffer=[],r.M=0,r.I=-1,r.R=-1,r.L=-1,r._=1/0,n&&"object"===c(n)&&(i=n,n=null),n){var o=ft(n);i.hostname=o.host,i.secure="https"===o.protocol||"wss"===o.protocol,i.port=o.port,o.query&&(i.query=o.query)}else i.host&&(i.hostname=ft(i.host).host);return $(r,i),r.secure=null!=i.secure?i.secure:"undefined"!=typeof location&&"https:"===location.protocol,i.hostname&&!i.port&&(i.port=r.secure?"443":"80"),r.hostname=i.hostname||("undefined"!=typeof location?location.hostname:"localhost"),r.port=i.port||("undefined"!=typeof location&&location.port?location.port:r.secure?"443":"80"),r.transports=[],r.D={},i.transports.forEach((function(t){var n=t.prototype.name;r.transports.push(n),r.D[n]=t})),r.opts=e({path:"/engine.io",agent:!1,withCredentials:!1,upgrade:!0,timestampParam:"t",rememberUpgrade:!1,addTrailingSlash:!0,rejectUnauthorized:!0,perMessageDeflate:{threshold:1024},transportOptions:{},closeOnBeforeunload:!1},i),r.opts.path=r.opts.path.replace(/\/$/,"")+(r.opts.addTrailingSlash?"/":""),"string"==typeof r.opts.query&&(r.opts.query=function(t){for(var n={},i=t.split("&"),r=0,e=i.length;r<e;r++){var o=i[r].split("=");n[decodeURIComponent(o[0])]=decodeURIComponent(o[1])}return n}(r.opts.query)),ct&&(r.opts.closeOnBeforeunload&&(r.P=function(){r.transport&&(r.transport.removeAllListeners(),r.transport.close())},addEventListener("beforeunload",r.P,!1)),"localhost"!==r.hostname&&(r.$=function(){r.F("transport close",{description:"network connection lost"})},at.push(r.$))),r.opts.withCredentials&&(r.V=void 0),r.q(),r}s(n,t);var i=n.prototype;return i.createTransport=function(t){var n=e({},this.opts.query);n.EIO=4,n.transport=t,this.id&&(n.sid=this.id);var i=e({},this.opts,{query:n,socket:this,hostname:this.hostname,secure:this.secure,port:this.port},this.opts.transportOptions[t]);return new this.D[t](i)},i.q=function(){var t=this;if(0!==this.transports.length){var i=this.opts.rememberUpgrade&&n.priorWebsocketSuccess&&-1!==this.transports.indexOf("websocket")?"websocket":this.transports[0];this.readyState="opening";var r=this.createTransport(i);r.open(),this.setTransport(r)}else this.setTimeoutFn((function(){t.emitReserved("error","No transports available")}),0)},i.setTransport=function(t){var n=this;this.transport&&this.transport.removeAllListeners(),this.transport=t,t.on("drain",this.X.bind(this)).on("packet",this.H.bind(this)).on("error",this.B.bind(this)).on("close",(function(t){return n.F("transport close",t)}))},i.onOpen=function(){this.readyState="open",n.priorWebsocketSuccess="websocket"===this.transport.name,this.emitReserved("open"),this.flush()},i.H=function(t){if("opening"===this.readyState||"open"===this.readyState||"closing"===this.readyState)switch(this.emitReserved("packet",t),this.emitReserved("heartbeat"),t.type){case"open":this.onHandshake(JSON.parse(t.data));break;case"ping":this.J("pong"),this.emitReserved("ping"),this.emitReserved("pong"),this.K();break;case"error":var n=new Error("server error");n.code=t.data,this.B(n);break;case"message":this.emitReserved("data",t.data),this.emitReserved("message",t.data)}},i.onHandshake=function(t){this.emitReserved("handshake",t),this.id=t.sid,this.transport.query.sid=t.sid,this.I=t.pingInterval,this.R=t.pingTimeout,this.L=t.maxPayload,this.onOpen(),"closed"!==this.readyState&&this.K()},i.K=function(){var t=this;this.clearTimeoutFn(this.Y);var n=this.I+this.R;this._=Date.now()+n,this.Y=this.setTimeoutFn((function(){t.F("ping timeout")}),n),this.opts.autoUnref&&this.Y.unref()},i.X=function(){this.writeBuffer.splice(0,this.M),this.M=0,0===this.writeBuffer.length?this.emitReserved("drain"):this.flush()},i.flush=function(){if("closed"!==this.readyState&&this.transport.writable&&!this.upgrading&&this.writeBuffer.length){var t=this.G();this.transport.send(t),this.M=t.length,this.emitReserved("flush")}},i.G=function(){if(!(this.L&&"polling"===this.transport.name&&this.writeBuffer.length>1))return this.writeBuffer;for(var t,n=1,i=0;i<this.writeBuffer.length;i++){var r=this.writeBuffer[i].data;if(r&&(n+="string"==typeof(t=r)?function(t){for(var n=0,i=0,r=0,e=t.length;r<e;r++)(n=t.charCodeAt(r))<128?i+=1:n<2048?i+=2:n<55296||n>=57344?i+=3:(r++,i+=4);return i}(t):Math.ceil(1.33*(t.byteLength||t.size))),i>0&&n>this.L)return this.writeBuffer.slice(0,i);n+=2}return this.writeBuffer},i.W=function(){var t=this;if(!this._)return!0;var n=Date.now()>this._;return n&&(this._=0,R((function(){t.F("ping timeout")}),this.setTimeoutFn)),n},i.write=function(t,n,i){return this.J("message",t,n,i),this},i.send=function(t,n,i){return this.J("message",t,n,i),this},i.J=function(t,n,i,r){if("function"==typeof n&&(r=n,n=void 0),"function"==typeof i&&(r=i,i=null),"closing"!==this.readyState&&"closed"!==this.readyState){(i=i||{}).compress=!1!==i.compress;var e={type:t,data:n,options:i};this.emitReserved("packetCreate",e),this.writeBuffer.push(e),r&&this.once("flush",r),this.flush()}},i.close=function(){var t=this,n=function(){t.F("forced close"),t.transport.close()},i=function i(){t.off("upgrade",i),t.off("upgradeError",i),n()},r=function(){t.once("upgrade",i),t.once("upgradeError",i)};return"opening"!==this.readyState&&"open"!==this.readyState||(this.readyState="closing",this.writeBuffer.length?this.once("drain",(function(){t.upgrading?r():n()})):this.upgrading?r():n()),this},i.B=function(t){if(n.priorWebsocketSuccess=!1,this.opts.tryAllTransports&&this.transports.length>1&&"opening"===this.readyState)return this.transports.shift(),this.q();this.emitReserved("error",t),this.F("transport error",t)},i.F=function(t,n){if("opening"===this.readyState||"open"===this.readyState||"closing"===this.readyState){if(this.clearTimeoutFn(this.Y),this.transport.removeAllListeners("close"),this.transport.close(),this.transport.removeAllListeners(),ct&&(this.P&&removeEventListener("beforeunload",this.P,!1),this.$)){var i=at.indexOf(this.$);-1!==i&&at.splice(i,1)}this.readyState="closed",this.id=null,this.emitReserved("close",t,n),this.writeBuffer=[],this.M=0}},n}(I);vt.protocol=4;var lt=function(t){function n(){var n;return(n=t.apply(this,arguments)||this).Z=[],n}s(n,t);var i=n.prototype;return i.onOpen=function(){if(t.prototype.onOpen.call(this),"open"===this.readyState&&this.opts.upgrade)for(var n=0;n<this.Z.length;n++)this.tt(this.Z[n])},i.tt=function(t){var n=this,i=this.createTransport(t),r=!1;vt.priorWebsocketSuccess=!1;var e=function(){r||(i.send([{type:"ping",data:"probe"}]),i.once("packet",(function(t){if(!r)if("pong"===t.type&&"probe"===t.data){if(n.upgrading=!0,n.emitReserved("upgrading",i),!i)return;vt.priorWebsocketSuccess="websocket"===i.name,n.transport.pause((function(){r||"closed"!==n.readyState&&(c(),n.setTransport(i),i.send([{type:"upgrade"}]),n.emitReserved("upgrade",i),i=null,n.upgrading=!1,n.flush())}))}else{var e=new Error("probe error");e.transport=i.name,n.emitReserved("upgradeError",e)}})))};function o(){r||(r=!0,c(),i.close(),i=null)}var s=function(t){var r=new Error("probe error: "+t);r.transport=i.name,o(),n.emitReserved("upgradeError",r)};function u(){s("transport closed")}function h(){s("socket closed")}function f(t){i&&t.name!==i.name&&o()}var c=function(){i.removeListener("open",e),i.removeListener("error",s),i.removeListener("close",u),n.off("close",h),n.off("upgrading",f)};i.once("open",e),i.once("error",s),i.once("close",u),this.once("close",h),this.once("upgrading",f),-1!==this.Z.indexOf("webtransport")&&"webtransport"!==t?this.setTimeoutFn((function(){r||i.open()}),200):i.open()},i.onHandshake=function(n){this.Z=this.nt(n.upgrades),t.prototype.onHandshake.call(this,n)},i.nt=function(t){for(var n=[],i=0;i<t.length;i++)~this.transports.indexOf(t[i])&&n.push(t[i]);return n},n}(vt),pt=function(t){function n(n){var i=arguments.length>1&&void 0!==arguments[1]?arguments[1]:{},r="object"===c(n)?n:i;return(!r.transports||r.transports&&"string"==typeof r.transports[0])&&(r.transports=(r.transports||["polling","websocket","webtransport"]).map((function(t){return st[t]})).filter((function(t){return!!t}))),t.call(this,n,r)||this}return s(n,t),n}(lt);pt.protocol;var dt="function"==typeof ArrayBuffer,yt=function(t){return"function"==typeof ArrayBuffer.isView?ArrayBuffer.isView(t):t.buffer instanceof ArrayBuffer},bt=Object.prototype.toString,wt="function"==typeof Blob||"undefined"!=typeof Blob&&"[object BlobConstructor]"===bt.call(Blob),gt="function"==typeof File||"undefined"!=typeof File&&"[object FileConstructor]"===bt.call(File);function mt(t){return dt&&(t instanceof ArrayBuffer||yt(t))||wt&&t instanceof Blob||gt&&t instanceof File}function kt(t,n){if(!t||"object"!==c(t))return!1;if(Array.isArray(t)){for(var i=0,r=t.length;i<r;i++)if(kt(t[i]))return!0;return!1}if(mt(t))return!0;if(t.toJSON&&"function"==typeof t.toJSON&&1===arguments.length)return kt(t.toJSON(),!0);for(var e in t)if(Object.prototype.hasOwnProperty.call(t,e)&&kt(t[e]))return!0;return!1}function At(t){var n=[],i=t.data,r=t;return r.data=jt(i,n),r.attachments=n.length,{packet:r,buffers:n}}function jt(t,n){if(!t)return t;if(mt(t)){var i={_placeholder:!0,num:n.length};return n.push(t),i}if(Array.isArray(t)){for(var r=new Array(t.length),e=0;e<t.length;e++)r[e]=jt(t[e],n);return r}if("object"===c(t)&&!(t instanceof Date)){var o={};for(var s in t)Object.prototype.hasOwnProperty.call(t,s)&&(o[s]=jt(t[s],n));return o}return t}function Et(t,n){return t.data=Ot(t.data,n),delete t.attachments,t}function Ot(t,n){if(!t)return t;if(t&&!0===t._placeholder){if("number"==typeof t.num&&t.num>=0&&t.num<n.length)return n[t.num];throw new Error("illegal attachments")}if(Array.isArray(t))for(var i=0;i<t.length;i++)t[i]=Ot(t[i],n);else if("object"===c(t))for(var r in t)Object.prototype.hasOwnProperty.call(t,r)&&(t[r]=Ot(t[r],n));return t}var Bt,St=["connect","connect_error","disconnect","disconnecting","newListener","removeListener"];!function(t){t[t.CONNECT=0]="CONNECT",t[t.DISCONNECT=1]="DISCONNECT",t[t.EVENT=2]="EVENT",t[t.ACK=3]="ACK",t[t.CONNECT_ERROR=4]="CONNECT_ERROR",t[t.BINARY_EVENT=5]="BINARY_EVENT",t[t.BINARY_ACK=6]="BINARY_ACK"}(Bt||(Bt={}));var Nt=function(){function t(t){this.replacer=t}var n=t.prototype;return n.encode=function(t){return t.type!==Bt.EVENT&&t.type!==Bt.ACK||!kt(t)?[this.encodeAsString(t)]:this.encodeAsBinary({type:t.type===Bt.EVENT?Bt.BINARY_EVENT:Bt.BINARY_ACK,nsp:t.nsp,data:t.data,id:t.id})},n.encodeAsString=function(t){var n=""+t.type;return t.type!==Bt.BINARY_EVENT&&t.type!==Bt.BINARY_ACK||(n+=t.attachments+"-"),t.nsp&&"/"!==t.nsp&&(n+=t.nsp+","),null!=t.id&&(n+=t.id),null!=t.data&&(n+=JSON.stringify(t.data,this.replacer)),n},n.encodeAsBinary=function(t){var n=At(t),i=this.encodeAsString(n.packet),r=n.buffers;return r.unshift(i),r},t}(),Ct=function(t){function n(n){var i;return(i=t.call(this)||this).reviver=n,i}s(n,t);var i=n.prototype;return i.add=function(n){var i;if("string"==typeof n){if(this.reconstructor)throw new Error("got plaintext data when reconstructing a packet");var r=(i=this.decodeString(n)).type===Bt.BINARY_EVENT;r||i.type===Bt.BINARY_ACK?(i.type=r?Bt.EVENT:Bt.ACK,this.reconstructor=new Tt(i),0===i.attachments&&t.prototype.emitReserved.call(this,"decoded",i)):t.prototype.emitReserved.call(this,"decoded",i)}else{if(!mt(n)&&!n.base64)throw new Error("Unknown type: "+n);if(!this.reconstructor)throw new Error("got binary data when not reconstructing a packet");(i=this.reconstructor.takeBinaryData(n))&&(this.reconstructor=null,t.prototype.emitReserved.call(this,"decoded",i))}},i.decodeString=function(t){var i=0,r={type:Number(t.charAt(0))};if(void 0===Bt[r.type])throw new Error("unknown packet type "+r.type);if(r.type===Bt.BINARY_EVENT||r.type===Bt.BINARY_ACK){for(var e=i+1;"-"!==t.charAt(++i)&&i!=t.length;);var o=t.substring(e,i);if(o!=Number(o)||"-"!==t.charAt(i))throw new Error("Illegal attachments");r.attachments=Number(o)}if("/"===t.charAt(i+1)){for(var s=i+1;++i;){if(","===t.charAt(i))break;if(i===t.length)break}r.nsp=t.substring(s,i)}else r.nsp="/";var u=t.charAt(i+1);if(""!==u&&Number(u)==u){for(var h=i+1;++i;){var f=t.charAt(i);if(null==f||Number(f)!=f){--i;break}if(i===t.length)break}r.id=Number(t.substring(h,i+1))}if(t.charAt(++i)){var c=this.tryParse(t.substr(i));if(!n.isPayloadValid(r.type,c))throw new Error("invalid payload");r.data=c}return r},i.tryParse=function(t){try{return JSON.parse(t,this.reviver)}catch(t){return!1}},n.isPayloadValid=function(t,n){switch(t){case Bt.CONNECT:return Mt(n);case Bt.DISCONNECT:return void 0===n;case Bt.CONNECT_ERROR:return"string"==typeof n||Mt(n);case Bt.EVENT:case Bt.BINARY_EVENT:return Array.isArray(n)&&("number"==typeof n[0]||"string"==typeof n[0]&&-1===St.indexOf(n[0]));case Bt.ACK:case Bt.BINARY_ACK:return Array.isArray(n)}},i.destroy=function(){this.reconstructor&&(this.reconstructor.finishedReconstruction(),this.reconstructor=null)},n}(I),Tt=function(){function t(t){this.packet=t,this.buffers=[],this.reconPack=t}var n=t.prototype;return n.takeBinaryData=function(t){if(this.buffers.push(t),this.buffers.length===this.reconPack.attachments){var n=Et(this.reconPack,this.buffers);return this.finishedReconstruction(),n}return null},n.finishedReconstruction=function(){this.reconPack=null,this.buffers=[]},t}();var Ut=Number.isInteger||function(t){return"number"==typeof t&&isFinite(t)&&Math.floor(t)===t};function Mt(t){return"[object Object]"===Object.prototype.toString.call(t)}var xt=Object.freeze({__proto__:null,protocol:5,get PacketType(){return Bt},Encoder:Nt,Decoder:Ct,isPacketValid:function(t){return"string"==typeof t.nsp&&(void 0===(n=t.id)||Ut(n))&&function(t,n){switch(t){case Bt.CONNECT:return void 0===n||Mt(n);case Bt.DISCONNECT:return void 0===n;case Bt.EVENT:return Array.isArray(n)&&("number"==typeof n[0]||"string"==typeof n[0]&&-1===St.indexOf(n[0]));case Bt.ACK:return Array.isArray(n);case Bt.CONNECT_ERROR:return"string"==typeof n||Mt(n);default:return!1}}(t.type,t.data);var n}});function It(t,n,i){return t.on(n,i),function(){t.off(n,i)}}var Rt=Object.freeze({connect:1,connect_error:1,disconnect:1,disconnecting:1,newListener:1,removeListener:1}),Lt=function(t){function n(n,i,r){var o;return(o=t.call(this)||this).connected=!1,o.recovered=!1,o.receiveBuffer=[],o.sendBuffer=[],o.it=[],o.rt=0,o.ids=0,o.acks={},o.flags={},o.io=n,o.nsp=i,r&&r.auth&&(o.auth=r.auth),o.l=e({},r),o.io.et&&o.open(),o}s(n,t);var o=n.prototype;return o.subEvents=function(){if(!this.subs){var t=this.io;this.subs=[It(t,"open",this.onopen.bind(this)),It(t,"packet",this.onpacket.bind(this)),It(t,"error",this.onerror.bind(this)),It(t,"close",this.onclose.bind(this))]}},o.connect=function(){return this.connected||(this.subEvents(),this.io.ot||this.io.open(),"open"===this.io.st&&this.onopen()),this},o.open=function(){return this.connect()},o.send=function(){for(var t=arguments.length,n=new Array(t),i=0;i<t;i++)n[i]=arguments[i];return n.unshift("message"),this.emit.apply(this,n),this},o.emit=function(t){var n,i,r;if(Rt.hasOwnProperty(t))throw new Error('"'+t.toString()+'" is a reserved event name');for(var e=arguments.length,o=new Array(e>1?e-1:0),s=1;s<e;s++)o[s-1]=arguments[s];if(o.unshift(t),this.l.retries&&!this.flags.fromQueue&&!this.flags.volatile)return this.ut(o),this;var u={type:Bt.EVENT,data:o,options:{}};if(u.options.compress=!1!==this.flags.compress,"function"==typeof o[o.length-1]){var h=this.ids++,f=o.pop();this.ht(h,f),u.id=h}var c=null===(i=null===(n=this.io.engine)||void 0===n?void 0:n.transport)||void 0===i?void 0:i.writable,a=this.connected&&!(null===(r=this.io.engine)||void 0===r?void 0:r.W());return this.flags.volatile&&!c||(a?(this.notifyOutgoingListeners(u),this.packet(u)):this.sendBuffer.push(u)),this.flags={},this},o.ht=function(t,n){var i,r=this,e=null!==(i=this.flags.timeout)&&void 0!==i?i:this.l.ackTimeout;if(void 0!==e){var o=this.io.setTimeoutFn((function(){delete r.acks[t];for(var i=0;i<r.sendBuffer.length;i++)r.sendBuffer[i].id===t&&r.sendBuffer.splice(i,1);n.call(r,new Error("operation has timed out"))}),e),s=function(){r.io.clearTimeoutFn(o);for(var t=arguments.length,i=new Array(t),e=0;e<t;e++)i[e]=arguments[e];n.apply(r,i)};s.withError=!0,this.acks[t]=s}else this.acks[t]=n},o.emitWithAck=function(t){for(var n=this,i=arguments.length,r=new Array(i>1?i-1:0),e=1;e<i;e++)r[e-1]=arguments[e];return new Promise((function(i,e){var o=function(t,n){return t?e(t):i(n)};o.withError=!0,r.push(o),n.emit.apply(n,[t].concat(r))}))},o.ut=function(t){var n,i=this;"function"==typeof t[t.length-1]&&(n=t.pop());var r={id:this.rt++,tryCount:0,pending:!1,args:t,flags:e({fromQueue:!0},this.flags)};t.push((function(t){if(i.it[0],null!==t)r.tryCount>i.l.retries&&(i.it.shift(),n&&n(t));else if(i.it.shift(),n){for(var e=arguments.length,o=new Array(e>1?e-1:0),s=1;s<e;s++)o[s-1]=arguments[s];n.apply(void 0,[null].concat(o))}return r.pending=!1,i.ft()})),this.it.push(r),this.ft()},o.ft=function(){var t=arguments.length>0&&void 0!==arguments[0]&&arguments[0];if(this.connected&&0!==this.it.length){var n=this.it[0];n.pending&&!t||(n.pending=!0,n.tryCount++,this.flags=n.flags,this.emit.apply(this,n.args))}},o.packet=function(t){t.nsp=this.nsp,this.io.ct(t)},o.onopen=function(){var t=this;"function"==typeof this.auth?this.auth((function(n){t.vt(n)})):this.vt(this.auth)},o.vt=function(t){this.packet({type:Bt.CONNECT,data:this.lt?e({pid:this.lt,offset:this.dt},t):t})},o.onerror=function(t){this.connected||this.emitReserved("connect_error",t)},o.onclose=function(t,n){this.connected=!1,delete this.id,this.emitReserved("disconnect",t,n),this.yt()},o.yt=function(){var t=this;Object.keys(this.acks).forEach((function(n){if(!t.sendBuffer.some((function(t){return String(t.id)===n}))){var i=t.acks[n];delete t.acks[n],i.withError&&i.call(t,new Error("socket has been disconnected"))}}))},o.onpacket=function(t){if(t.nsp===this.nsp)switch(t.type){case Bt.CONNECT:t.data&&t.data.sid?this.onconnect(t.data.sid,t.data.pid):this.emitReserved("connect_error",new Error("It seems you are trying to reach a Socket.IO server in v2.x with a v3.x client, but they are not compatible (more information here: https://socket.io/docs/v3/migrating-from-2-x-to-3-0/)"));break;case Bt.EVENT:case Bt.BINARY_EVENT:this.onevent(t);break;case Bt.ACK:case Bt.BINARY_ACK:this.onack(t);break;case Bt.DISCONNECT:this.ondisconnect();break;case Bt.CONNECT_ERROR:this.destroy();var n=new Error(t.data.message);n.data=t.data.data,this.emitReserved("connect_error",n)}},o.onevent=function(t){var n=t.data||[];null!=t.id&&n.push(this.ack(t.id)),this.connected?this.emitEvent(n):this.receiveBuffer.push(Object.freeze(n))},o.emitEvent=function(n){if(this.bt&&this.bt.length){var i,e=r(this.bt.slice());try{for(e.s();!(i=e.n()).done;){i.value.apply(this,n)}}catch(t){e.e(t)}finally{e.f()}}t.prototype.emit.apply(this,n),this.lt&&n.length&&"string"==typeof n[n.length-1]&&(this.dt=n[n.length-1])},o.ack=function(t){var n=this,i=!1;return function(){if(!i){i=!0;for(var r=arguments.length,e=new Array(r),o=0;o<r;o++)e[o]=arguments[o];n.packet({type:Bt.ACK,id:t,data:e})}}},o.onack=function(t){var n=this.acks[t.id];"function"==typeof n&&(delete this.acks[t.id],n.withError&&t.data.unshift(null),n.apply(this,t.data))},o.onconnect=function(t,n){this.id=t,this.recovered=n&&this.lt===n,this.lt=n,this.connected=!0,this.emitBuffered(),this.ft(!0),this.emitReserved("connect")},o.emitBuffered=function(){var t=this;this.receiveBuffer.forEach((function(n){return t.emitEvent(n)})),this.receiveBuffer=[],this.sendBuffer.forEach((function(n){t.notifyOutgoingListeners(n),t.packet(n)})),this.sendBuffer=[]},o.ondisconnect=function(){this.destroy(),this.onclose("io server disconnect")},o.destroy=function(){this.subs&&(this.subs.forEach((function(t){return t()})),this.subs=void 0),this.io.wt(this)},o.disconnect=function(){return this.connected&&this.packet({type:Bt.DISCONNECT}),this.destroy(),this.connected&&this.onclose("io client disconnect"),this},o.close=function(){return this.disconnect()},o.compress=function(t){return this.flags.compress=t,this},o.timeout=function(t){return this.flags.timeout=t,this},o.onAny=function(t){return this.bt=this.bt||[],this.bt.push(t),this},o.prependAny=function(t){return this.bt=this.bt||[],this.bt.unshift(t),this},o.offAny=function(t){if(!this.bt)return this;if(t){for(var n=this.bt,i=0;i<n.length;i++)if(t===n[i])return n.splice(i,1),this}else this.bt=[];return this},o.listenersAny=function(){return this.bt||[]},o.onAnyOutgoing=function(t){return this.gt=this.gt||[],this.gt.push(t),this},o.prependAnyOutgoing=function(t){return this.gt=this.gt||[],this.gt.unshift(t),this},o.offAnyOutgoing=function(t){if(!this.gt)return this;if(t){for(var n=this.gt,i=0;i<n.length;i++)if(t===n[i])return n.splice(i,1),this}else this.gt=[];return this},o.listenersAnyOutgoing=function(){return this.gt||[]},o.notifyOutgoingListeners=function(t){if(this.gt&&this.gt.length){var n,i=r(this.gt.slice());try{for(i.s();!(n=i.n()).done;){n.value.apply(this,t.data)}}catch(t){i.e(t)}finally{i.f()}}},i(n,[{key:"disconnected",get:function(){return!this.connected}},{key:"active",get:function(){return!!this.subs}},{key:"volatile",get:function(){return this.flags.volatile=!0,this}}])}(I);function _t(t){t=t||{},this.ms=t.min||100,this.max=t.max||1e4,this.factor=t.factor||2,this.jitter=t.jitter>0&&t.jitter<=1?t.jitter:0,this.attempts=0}_t.prototype.duration=function(){var t=this.ms*Math.pow(this.factor,this.attempts++);if(this.jitter){var n=Math.random(),i=Math.floor(n*this.jitter*t);t=1&Math.floor(10*n)?t+i:t-i}return 0|Math.min(t,this.max)},_t.prototype.reset=function(){this.attempts=0},_t.prototype.setMin=function(t){this.ms=t},_t.prototype.setMax=function(t){this.max=t},_t.prototype.setJitter=function(t){this.jitter=t};var Dt=function(t){function n(n,i){var r,e;(r=t.call(this)||this).nsps={},r.subs=[],n&&"object"===c(n)&&(i=n,n=void 0),(i=i||{}).path=i.path||"/socket.io",r.opts=i,$(r,i),r.reconnection(!1!==i.reconnection),r.reconnectionAttempts(i.reconnectionAttempts||1/0),r.reconnectionDelay(i.reconnectionDelay||1e3),r.reconnectionDelayMax(i.reconnectionDelayMax||5e3),r.randomizationFactor(null!==(e=i.randomizationFactor)&&void 0!==e?e:.5),r.backoff=new _t({min:r.reconnectionDelay(),max:r.reconnectionDelayMax(),jitter:r.randomizationFactor()}),r.timeout(null==i.timeout?2e4:i.timeout),r.st="closed",r.uri=n;var o=i.parser||xt;return r.encoder=new o.Encoder,r.decoder=new o.Decoder,r.et=!1!==i.autoConnect,r.et&&r.open(),r}s(n,t);var i=n.prototype;return i.reconnection=function(t){return arguments.length?(this.kt=!!t,t||(this.skipReconnect=!0),this):this.kt},i.reconnectionAttempts=function(t){return void 0===t?this.At:(this.At=t,this)},i.reconnectionDelay=function(t){var n;return void 0===t?this.jt:(this.jt=t,null===(n=this.backoff)||void 0===n||n.setMin(t),this)},i.randomizationFactor=function(t){var n;return void 0===t?this.Et:(this.Et=t,null===(n=this.backoff)||void 0===n||n.setJitter(t),this)},i.reconnectionDelayMax=function(t){var n;return void 0===t?this.Ot:(this.Ot=t,null===(n=this.backoff)||void 0===n||n.setMax(t),this)},i.timeout=function(t){return arguments.length?(this.Bt=t,this):this.Bt},i.maybeReconnectOnOpen=function(){!this.ot&&this.kt&&0===this.backoff.attempts&&this.reconnect()},i.open=function(t){var n=this;if(~this.st.indexOf("open"))return this;this.engine=new pt(this.uri,this.opts);var i=this.engine,r=this;this.st="opening",this.skipReconnect=!1;var e=It(i,"open",(function(){r.onopen(),t&&t()})),o=function(i){n.cleanup(),n.st="closed",n.emitReserved("error",i),t?t(i):n.maybeReconnectOnOpen()},s=It(i,"error",o);if(!1!==this.Bt){var u=this.Bt,h=this.setTimeoutFn((function(){e(),o(new Error("timeout")),i.close()}),u);this.opts.autoUnref&&h.unref(),this.subs.push((function(){n.clearTimeoutFn(h)}))}return this.subs.push(e),this.subs.push(s),this},i.connect=function(t){return this.open(t)},i.onopen=function(){this.cleanup(),this.st="open",this.emitReserved("open");var t=this.engine;this.subs.push(It(t,"ping",this.onping.bind(this)),It(t,"data",this.ondata.bind(this)),It(t,"error",this.onerror.bind(this)),It(t,"close",this.onclose.bind(this)),It(this.decoder,"decoded",this.ondecoded.bind(this)))},i.onping=function(){this.emitReserved("ping")},i.ondata=function(t){try{this.decoder.add(t)}catch(t){this.onclose("parse error",t)}},i.ondecoded=function(t){var n=this;R((function(){n.emitReserved("packet",t)}),this.setTimeoutFn)},i.onerror=function(t){this.emitReserved("error",t)},i.socket=function(t,n){var i=this.nsps[t];return i?this.et&&!i.active&&i.connect():(i=new Lt(this,t,n),this.nsps[t]=i),i},i.wt=function(t){for(var n=0,i=Object.keys(this.nsps);n<i.length;n++){var r=i[n];if(this.nsps[r].active)return}this.St()},i.ct=function(t){for(var n=this.encoder.encode(t),i=0;i<n.length;i++)this.engine.write(n[i],t.options)},i.cleanup=function(){this.subs.forEach((function(t){return t()})),this.subs.length=0,this.decoder.destroy()},i.St=function(){this.skipReconnect=!0,this.ot=!1,this.onclose("forced close")},i.disconnect=function(){return this.St()},i.onclose=function(t,n){var i;this.cleanup(),null===(i=this.engine)||void 0===i||i.close(),this.backoff.reset(),this.st="closed",this.emitReserved("close",t,n),this.kt&&!this.skipReconnect&&this.reconnect()},i.reconnect=function(){var t=this;if(this.ot||this.skipReconnect)return this;var n=this;if(this.backoff.attempts>=this.At)this.backoff.reset(),this.emitReserved("reconnect_failed"),this.ot=!1;else{var i=this.backoff.duration();this.ot=!0;var r=this.setTimeoutFn((function(){n.skipReconnect||(t.emitReserved("reconnect_attempt",n.backoff.attempts),n.skipReconnect||n.open((function(i){i?(n.ot=!1,n.reconnect(),t.emitReserved("reconnect_error",i)):n.onreconnect()})))}),i);this.opts.autoUnref&&r.unref(),this.subs.push((function(){t.clearTimeoutFn(r)}))}},i.onreconnect=function(){var t=this.backoff.attempts;this.ot=!1,this.backoff.reset(),this.emitReserved("reconnect",t)},n}(I),Pt={};function $t(t,n){"object"===c(t)&&(n=t,t=void 0);var i,r=function(t){var n=arguments.length>1&&void 0!==arguments[1]?arguments[1]:"",i=arguments.length>2?arguments[2]:void 0,r=t;i=i||"undefined"!=typeof location&&location,null==t&&(t=i.protocol+"//"+i.host),"string"==typeof t&&("/"===t.charAt(0)&&(t="/"===t.charAt(1)?i.protocol+t:i.host+t),/^(https?|wss?):\/\//.test(t)||(t=void 0!==i?i.protocol+"//"+t:"https://"+t),r=ft(t)),r.port||(/^(http|ws)$/.test(r.protocol)?r.port="80":/^(http|ws)s$/.test(r.protocol)&&(r.port="443")),r.path=r.path||"/";var e=-1!==r.host.indexOf(":")?"["+r.host+"]":r.host;return r.id=r.protocol+"://"+e+":"+r.port+n,r.href=r.protocol+"://"+e+(i&&i.port===r.port?"":":"+r.port),r}(t,(n=n||{}).path||"/socket.io"),e=r.source,o=r.id,s=r.path,u=Pt[o]&&s in Pt[o].nsps;return n.forceNew||n["force new connection"]||!1===n.multiplex||u?i=new Dt(e,n):(Pt[o]||(Pt[o]=new Dt(e,n)),i=Pt[o]),r.query&&!n.query&&(n.query=r.queryKey),i.socket(r.path,n)}return e($t,{Manager:Dt,Socket:Lt,io:$t,connect:$t}),$t}));

</script></head>
<body>

<div class="fusion">
  
  <div class="hd">
    <div class="brand">
      <div class="brand-mark"></div>
      <div class="brand-txt">
        <b>OpenRouter Fusion</b>
        <span id="modelLine">multi-model deliberation</span>
      </div>
    </div>
    <div class="hd-spacer"></div>
    <span class="elapsed" id="elapsed"></span>
    <div class="status" id="status" data-state="idle">
      <span class="live-dot"></span><span id="statusLbl">Connecting</span>
    </div>
    <button class="ctl" id="copyAllBtn" type="button" title="Copy the whole deliberation">
      <svg class="i-copy" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg><svg class="i-done" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6L9 17l-5-5"/></svg><span class="ctl-lbl">Copy all</span>
    </button>
  </div>

  <div class="rail" id="rail"></div>

  <div class="body">
    
    <div class="sec hidden" id="sec-preamble">
      <div class="preamble">
        <svg class="q" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M8 9h8M8 13h5"/><path d="M21 12a8 8 0 0 1-11.6 7.1L3 21l1.9-6.4A8 8 0 1 1 21 12z"/></svg>
        <div id="preambleTxt"></div>
      </div>
    </div>

    <div class="sec hidden" id="sec-roster">
      <div class="sec-h">
        <svg class="ic" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="9" cy="8" r="3"/><circle cx="17" cy="9" r="2.4"/><path d="M3 19c0-3 2.7-5 6-5s6 2 6 5M15.5 19c0-2 .9-3.4 2.5-4 2 .2 3.8 1.8 4 4"/></svg>
        <span class="ttl">The Panel</span>
        <span class="chip-count" id="rosterCount">0</span>
        <span class="rule"></span>
        <span class="elapsed" id="rosterNote"></span>
      </div>
      <div class="roster" id="roster"></div>
    </div>

    <div class="sec hidden" id="sec-analysis">
      <div class="analysis" id="analysis">
        <div class="loading"><span class="spin"></span> Judge is comparing the answers…</div>
      </div>
    </div>

    <div class="sec hidden" id="sec-final">
      <div class="final-wrap">
        <div class="final-head">
          <span class="av" id="finalAv">C</span>
          <b>Final answer</b>
          <span class="sub" id="finalSub">written from the analysis</span>
          <button class="copy-btn" id="copyFinalBtn" type="button" title="Copy the final answer" aria-label="Copy final answer" style="margin-left:auto;"><svg class="i-copy" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg><svg class="i-done" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6L9 17l-5-5"/></svg></button>
        </div>
        <div id="synthArea"></div>
        <div class="md" id="finalMd"></div>
      </div>
    </div>

    <div class="sec hidden" id="sec-footer">
      <div class="footer" id="footer"></div>
    </div>
  </div>
</div>

<script>
"use strict";
(function(){
  var DATA = {};
  var panelCount = 0;
  var NAMES = /*__FUSION_NAMES_JSON__*/{};

  function clean(id){ return (id||'').replace(/^~/,''); }
  function hashIdx(s){ var h=0; for(var i=0;i<s.length;i++){ h=(h*31 + s.charCodeAt(i))>>>0; } return (h%8)+1; }
  function prettySlug(s){ return String(s||'').split(/[-_]/).map(function(w){ return w ? w.charAt(0).toUpperCase()+w.slice(1) : w; }).join(' '); }
  var VENDORCLS = {anthropic:'anthropic', google:'google', 'google-vertex':'google', openai:'openai', deepseek:'deepseek', moonshotai:'moonshot', 'x-ai':'xai', mistralai:'mistral', 'meta-llama':'meta', qwen:'qwen', cohere:'cohere', microsoft:'meta', perplexity:'xai', amazon:'meta', nvidia:'meta'};
  function prettyLabel(label, vk){
    if (!label) return label;
    var ci = label.indexOf(': ');
    if (ci > 0 && ci <= 16) return label.slice(ci + 2);
    var v = (vk||'').replace(/[^a-z0-9]/gi,'');
    var sp = label.indexOf(' ');
    if (v && sp > 0 && label.slice(0, sp).toLowerCase().replace(/[^a-z0-9]/gi,'') === v) return label.slice(sp + 1);
    return label;
  }
  function modelMeta(id){
    var c = clean(id); var parts = c.split('/');
    var vk = (parts[0]||'').toLowerCase();
    var slug = (parts[parts.length-1]||c).replace(/-(latest|preview|instruct)$/i,'');
    var label = prettyLabel(NAMES[c] || NAMES[id] || prettySlug(slug), vk);
    return {label: label, vendor: parts[0]||'', initial: ((parts[0]||'?').charAt(0)||'?').toUpperCase(), cls: VENDORCLS[vk] || ('c'+hashIdx(vk||c))};
  }
  var COLORVAR = {anthropic:'--m-judge', judge:'--m-judge', google:'--m-gemini', openai:'--c8', deepseek:'--m-deepseek', moonshot:'--m-kimi', xai:'--c5', mistral:'--c7', meta:'--c6', qwen:'--c4', cohere:'--c3',
    c1:'--c1',c2:'--c2',c3:'--c3',c4:'--c4',c5:'--c5',c6:'--c6',c7:'--c7',c8:'--c8'};
  function avColor(cls){ return 'var('+(COLORVAR[cls]||'--c1')+')'; }

  function esc(s){return String(s==null?'':s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;');}

  function safeHref(h){h=String(h==null?'':h).trim(); if(/["'<>\s]/.test(h)) return '#'; return /^(https?:\/\/|\/|#|mailto:)/i.test(h) ? h : '#';}
  function escTag(s){ return String(s==null?'':s).replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;'); }
  function inline(t){
    t = String(t==null?'':t).split(String.fromCharCode(0)).join('');
    var codes = [], Z = String.fromCharCode(0);
    t = t.replace(/`([^`]+)`/g, function(_,c){ codes.push('<code>'+escTag(c)+'</code>'); return Z+(codes.length-1)+Z; });
    t = t.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, function(_,txt,href){ var raw=href.replace(/&lt;/g,'<').replace(/&gt;/g,'>').replace(/&quot;/g,'"').replace(/&#39;/g,"'").replace(/&amp;/g,'&'); return '<a href="'+esc(safeHref(raw))+'" target="_blank" rel="noopener">'+escTag(txt)+'</a>'; });
    t = t.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    t = t.replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>');
    t = t.replace(/(^|\s)_([^_\n]+)_(?=\s|$|[.,!?])/g, '$1<em>$2</em>');
    for (var k=0;k<codes.length;k++){ t = t.split(Z+k+Z).join(codes[k]); }
    return t;
  }
  function splitRow(line){
    var s = line.trim().replace(/^\|/,'').replace(/\|$/,'');
    var out=[], cur='', e=false;
    for (var i=0;i<s.length;i++){ var ch=s[i];
      if(e){cur+=ch;e=false;} else if(ch==='\\'){cur+=ch;e=true;}
      else if(ch==='|'){out.push(cur);cur='';} else cur+=ch; }
    out.push(cur);
    return out.map(function(c){return c.trim();});
  }
  function renderMarkdown(src){
    src = String(src==null?'':src).replace(/\r\n/g,'\n');
    var lines = src.split('\n');
    var html=[], i=0;
    while (i < lines.length){
      var line = lines[i];

      var fence = line.match(/^\s*```(\w*)\s*$/);
      if (fence){
        var code=[]; i++;
        while(i<lines.length && !/^\s*```\s*$/.test(lines[i])){ code.push(lines[i]); i++; }
        i++;
        html.push('<pre><code>'+esc(code.join('\n'))+'</code></pre>');
        continue;
      }

      if (/\|/.test(line) && i+1<lines.length && /^\s*\|?[\s:\-|]+\|?\s*$/.test(lines[i+1]) && /-/.test(lines[i+1])){
        var head = splitRow(line);
        i+=2;
        var rows=[];
        while(i<lines.length && /\|/.test(lines[i]) && lines[i].trim()!==''){ rows.push(splitRow(lines[i])); i++; }
        var t='<table><thead><tr>';
        head.forEach(function(h){ t+='<th>'+inline(esc(h))+'</th>'; });
        t+='</tr></thead><tbody>';
        rows.forEach(function(r){ t+='<tr>'; for(var c=0;c<head.length;c++){ t+='<td>'+inline(esc(r[c]||''))+'</td>'; } t+='</tr>'; });
        t+='</tbody></table>';
        html.push(t);
        continue;
      }

      var h = line.match(/^(#{1,4})\s+(.*)$/);
      if (h){ var lv=h[1].length; html.push('<h'+lv+'>'+inline(esc(h[2].trim()))+'</h'+lv+'>'); i++; continue; }

      if (/^\s*(---+|\*\*\*+|___+)\s*$/.test(line)){ html.push('<hr>'); i++; continue; }

      if (/^\s*>\s?/.test(line)){
        var bq=[];
        while(i<lines.length && /^\s*>\s?/.test(lines[i])){ bq.push(lines[i].replace(/^\s*>\s?/,'')); i++; }
        html.push('<blockquote>'+renderMarkdown(bq.join('\n'))+'</blockquote>');
        continue;
      }

      if (/^\s*[-*+]\s+/.test(line)){
        var items=[];
        while(i<lines.length && /^\s*[-*+]\s+/.test(lines[i])){ items.push(lines[i].replace(/^\s*[-*+]\s+/,'')); i++; }
        html.push('<ul>'+items.map(function(it){return '<li>'+inline(esc(it))+'</li>';}).join('')+'</ul>');
        continue;
      }

      if (/^\s*\d+[.)]\s+/.test(line)){
        var m0=line.match(/^\s*(\d+)[.)]\s+/); var startN=m0?parseInt(m0[1],10):1;
        var oi=[];
        while(i<lines.length && /^\s*\d+[.)]\s+/.test(lines[i])){ oi.push(lines[i].replace(/^\s*\d+[.)]\s+/,'')); i++; }
        html.push('<ol'+(startN>1?' start="'+startN+'"':'')+'>'+oi.map(function(it){return '<li>'+inline(esc(it))+'</li>';}).join('')+'</ol>');
        continue;
      }

      if (/^\s*$/.test(line)){ i++; continue; }

      var para=[line]; i++;
      while(i<lines.length && !/^\s*$/.test(lines[i]) && !/^\s*(#{1,4}\s|[-*+]\s|\d+[.)]\s|>|```)/.test(lines[i]) && !/^\s*(---+|\*\*\*+|___+)\s*$/.test(lines[i])){
        para.push(lines[i]); i++;
      }
      html.push('<p>'+inline(esc(para.join(' ')))+'</p>');
    }
    return html.join('');
  }

  function svg(path, extra){ return '<svg class="ic" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '+(extra||'')+'>'+path+'</svg>'; }

  function copyIcon(){
    return '<svg class="i-copy" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg>'
      +  '<svg class="i-done" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6L9 17l-5-5"/></svg>';
  }
  function flashCopied(btn){
    if (!btn) return;
    btn.classList.add('copied');
    var l = btn.querySelector('.ctl-lbl'), o = null;
    if (l){ o = l.textContent; l.textContent = 'Copied'; }
    setTimeout(function(){ btn.classList.remove('copied'); if (l) l.textContent = o; }, 1500);
  }

  function resolveVars(html){
    var cs = getComputedStyle(document.documentElement);
    return String(html).replace(/var\(\s*(--[\w-]+)\s*\)/g, function(_, n){ return (cs.getPropertyValue(n).trim() || 'inherit'); });
  }
  function wrapHtml(inner){
    var cs = getComputedStyle(document.documentElement);
    return '<div style="font-family:-apple-system,BlinkMacSystemFont,\'Segoe UI\',Roboto,sans-serif;'
      + 'color:'+(cs.getPropertyValue('--text').trim()||'#1e293b')+';font-size:13.5px;line-height:1.6;">'
      + resolveVars(inner) + '</div>';
  }
  function writeClipboard(html, text){
    var ok = false;
    function onCopy(e){ try{ e.clipboardData.setData('text/html', html); e.clipboardData.setData('text/plain', text); e.preventDefault(); }catch(_){} }
    document.addEventListener('copy', onCopy, true);
    try{
      var sel = window.getSelection(); var saved = [];
      for (var i=0;i<sel.rangeCount;i++) saved.push(sel.getRangeAt(i));
      var holder = document.createElement('div');
      holder.textContent = text;
      holder.setAttribute('style','position:fixed;left:-9999px;top:0;white-space:pre-wrap;');
      document.body.appendChild(holder);
      var r = document.createRange(); r.selectNodeContents(holder);
      sel.removeAllRanges(); sel.addRange(r);
      ok = document.execCommand('copy');
      sel.removeAllRanges(); document.body.removeChild(holder);
      saved.forEach(function(rg){ sel.addRange(rg); });
    }catch(err){ ok = false; }
    document.removeEventListener('copy', onCopy, true);
    if (!ok && navigator.clipboard && navigator.clipboard.write && typeof ClipboardItem !== 'undefined'){
      try{ navigator.clipboard.write([new ClipboardItem({
        'text/html': new Blob([html],{type:'text/html'}),
        'text/plain': new Blob([text],{type:'text/plain'})
      })]); ok = true; }catch(e2){}
    }
    return ok;
  }

  function copyElement(el, plain, stripSel){
    if (!el) return false;
    var node = el.cloneNode(true);
    if (stripSel) [].forEach.call(node.querySelectorAll(stripSel), function(x){ if (x.parentNode) x.parentNode.removeChild(x); });
    var html = wrapHtml(node.innerHTML);
    var text = (plain != null) ? plain : (el.textContent || '').replace(/[ \t]+\n/g,'\n').replace(/\n{3,}/g,'\n\n').trim();
    return writeClipboard(html, text);
  }

  var _collected = {panels:[], analysis:null, judge:null, usage:null, model:null};
  function recordPanel(id, content, reasoning){
    for (var i=0;i<_collected.panels.length;i++){ if (_collected.panels[i].model===id){ _collected.panels[i].content=content; if (reasoning) _collected.panels[i].reasoning=reasoning; return; } }
    _collected.panels.push({model:id, content:content, reasoning:reasoning||''});
  }
  function avHex(cls){ return (getComputedStyle(document.documentElement).getPropertyValue(COLORVAR[cls]||'--c1').trim() || '#888'); }
  function mTag(id){ var m=modelMeta(id); return '<strong style="color:'+avHex(m.cls)+'">'+esc(m.label)+'</strong>'; }
  function analysisToHtml(a, jId){
    if (!a) return '';
    var jm = modelMeta(jId || _judge || DATA.judge_model);
    var H = '<h2>The Judge’s Analysis</h2>'
      + '<p><em>How the '+panelCount+' answers compare — the value Fusion adds.</em> Judge: <strong style="color:'+avHex(jm.cls)+'">'+esc(jm.label)+'</strong></p>';
    var cons=(a.consensus||[]);
    if (cons.length){ H+='<h3>Consensus ('+cons.length+')</h3><ul>'; cons.forEach(function(c){ H+='<li>'+inline(esc(c))+'</li>'; }); H+='</ul>'; }
    var contras=(a.contradictions||[]);
    if (contras.length){
      H+='<h3>Contradictions ('+contras.length+')</h3>';
      contras.forEach(function(c){
        H+='<p><strong>'+inline(esc(c.topic||''))+'</strong></p><ul>';
        (c.stances||[]).forEach(function(s){
          if (s.model==='evidence') H+='<li>⚠️ <strong style="color:'+avHex('judge')+'">Fact-check — Judge evidence</strong>: '+inline(esc(s.stance||''))+'</li>';
          else H+='<li>'+mTag(s.model)+': '+inline(esc(s.stance||''))+'</li>';
        });
        H+='</ul>';
      });
    }
    var cov=(a.partial_coverage||[]);
    if (cov.length){
      H+='<h3>Partial coverage ('+cov.length+')</h3><ul>';
      cov.forEach(function(p){ var who=(p.models||[]).map(function(id){ return esc(modelMeta(id).label); }).join(', '); H+='<li><em>'+who+'</em> — '+inline(esc(p.point||''))+'</li>'; });
      H+='</ul>';
    }
    var ins=(a.unique_insights||[]);
    if (ins.length){
      H+='<h3>Unique insights ('+ins.length+')</h3><ul>';
      ins.forEach(function(u){ H+='<li>'+mTag(u.model)+': '+inline(esc(u.insight||''))+'</li>'; });
      H+='</ul>';
    }
    var bl=(a.blind_spots||[]).filter(function(b){ return b && String(b).replace(/[^\w]/g,'').length>1; });
    if (bl.length){ H+='<h3>Blind spots ('+bl.length+')</h3><ul>'; bl.forEach(function(b){ H+='<li>'+inline(esc(b))+'</li>'; }); H+='</ul>'; }
    return H;
  }
  function analysisToText(a, jId){
    if (!a) return '';
    var jm = modelMeta(jId || _judge || DATA.judge_model);
    var L = ['## The Judge’s Analysis', '_How the '+panelCount+' answers compare._ Judge: '+jm.label, ''];
    var cons=(a.consensus||[]); if (cons.length){ L.push('### Consensus ('+cons.length+')'); cons.forEach(function(c){ L.push('- '+c); }); L.push(''); }
    var contras=(a.contradictions||[]); if (contras.length){ L.push('### Contradictions ('+contras.length+')'); contras.forEach(function(c){ L.push('**'+(c.topic||'')+'**'); (c.stances||[]).forEach(function(s){ if (s.model==='evidence') L.push('- [Fact-check / Judge evidence]: '+(s.stance||'')); else L.push('- **'+modelMeta(s.model).label+'**: '+(s.stance||'')); }); L.push(''); }); }
    var cov=(a.partial_coverage||[]); if (cov.length){ L.push('### Partial coverage ('+cov.length+')'); cov.forEach(function(p){ var who=(p.models||[]).map(function(id){ return modelMeta(id).label; }).join(', '); L.push('- ('+who+') '+(p.point||'')); }); L.push(''); }
    var ins=(a.unique_insights||[]); if (ins.length){ L.push('### Unique insights ('+ins.length+')'); ins.forEach(function(u){ L.push('- **'+modelMeta(u.model).label+'**: '+(u.insight||'')); }); L.push(''); }
    var bl=(a.blind_spots||[]).filter(function(b){ return b && String(b).replace(/[^\w]/g,'').length>1; }); if (bl.length){ L.push('### Blind spots ('+bl.length+')'); bl.forEach(function(b){ L.push('- '+b); }); L.push(''); }
    return L.join('\n');
  }
  function buildAll(mode){
    var H = (mode==='html'), parts=[];
    if (preambleBuf) parts.push(H ? '<p><em>'+inline(esc(preambleBuf))+'</em></p>' : '> '+preambleBuf+'\n');
    if (_collected.panels.length){
      parts.push(H ? '<h2>The Panel ('+_collected.panels.length+' models)</h2>' : '## The Panel ('+_collected.panels.length+' models)\n');
      _collected.panels.forEach(function(p){
        var m=modelMeta(p.model);
        if (H) parts.push('<h3 style="color:'+avHex(m.cls)+'">'+esc(m.label)+'</h3>'
          + (p.reasoning ? '<details><summary>'+esc(m.label)+' — thinking</summary><div>'+renderMarkdown(p.reasoning)+'</div></details>' : '')
          + '<div>'+renderMarkdown(p.content)+'</div>');
        else parts.push('### '+m.label+' ('+clean(p.model)+')\n\n'
          + (p.reasoning ? '#### Thinking\n\n'+p.reasoning+'\n\n' : '')
          + p.content+'\n');
      });
    }
    if (_collected.analysis) parts.push(H ? analysisToHtml(_collected.analysis, _collected.judge) : analysisToText(_collected.analysis, _collected.judge));
    if (_collected.judgeThink) parts.push(H ? '<h3>Judge — thinking</h3><div>'+renderMarkdown(_collected.judgeThink)+'</div>' : '### Judge — thinking\n\n'+_collected.judgeThink+'\n');
    if (finalBuf) parts.push(H ? '<h2>Final answer</h2><div>'+renderMarkdown(finalBuf)+'</div>' : '## Final answer\n\n'+finalBuf+'\n');
    if (_collected.synthThink) parts.push(H ? '<h3>Final answer — thinking</h3><div>'+renderMarkdown(_collected.synthThink)+'</div>' : '### Final answer — thinking\n\n'+_collected.synthThink+'\n');
    var u=_collected.usage;
    if (u){ var line='Cost $'+((u.cost||0).toFixed(4))+' · '+((u.total_tokens||0).toLocaleString())+' tokens · '+(_sawSynthesis ? (panelCount+2)+' model calls' : (panelCount+1)+' models'); parts.push(H ? '<hr><p><em>'+esc(line)+'</em></p>' : '\n---\n'+line); }
    return parts.join(H ? '' : '\n');
  }

  var PHASES = [
    {key:'preamble', lbl:'Intent',   sub:''},
    {key:'panel',    lbl:'Panel',    sub:''},
    {key:'answers',  lbl:'Answers',  sub:''},
    {key:'judge',    lbl:'Judge',    sub:''},
    {key:'answer',   lbl:'Answer',   sub:''}
  ];
  (function buildRail(){
    var r = document.getElementById('rail'); var h='';
    PHASES.forEach(function(p){
      h += '<div class="step" data-k="'+p.key+'">'
         +   '<div class="step-top"><div class="step-node"></div><div class="step-line"></div></div>'
         +   '<div class="step-lbl">'+p.lbl+'</div>'
         +   '<div class="step-sub">'+p.sub+'</div>'
         + '</div>';
    });
    r.innerHTML = h;
  })();
  function setPhase(key){
    var hit=false;
    PHASES.forEach(function(p){
      var el = document.querySelector('.step[data-k="'+p.key+'"]');
      el.classList.remove('active');
      if (p.key===key){ el.classList.add('active'); el.classList.remove('done'); hit=true; }
      else if (!hit){ el.classList.add('done'); }
      else { el.classList.remove('done'); }
    });
  }
  function railAllDone(){
    PHASES.forEach(function(p){ var el=document.querySelector('.step[data-k="'+p.key+'"]'); el.classList.remove('active'); el.classList.add('done'); });
  }

  var STATUS = {
    connecting:{lbl:'Connecting',   st:'live'},
    deliberating:{lbl:'Deliberating', st:'live'},
    judging:{lbl:'Judge analysing', st:'live'},
    writing:{lbl:'Writing answer', st:'live'},
    done:{lbl:'Complete',        st:'done'},
    error:{lbl:'Error',          st:'error'}
  };
  function setStatus(k){
    var s = STATUS[k]||STATUS.connecting;
    document.getElementById('statusLbl').textContent = s.lbl;
    document.getElementById('status').setAttribute('data-state', s.st);
  }

  var _clockStart = 0, _clockTimer = null, _clockFrozen = null;
  function fmt(ms){ var s=Math.round(ms/1000); if(s<0)s=0; var m=Math.floor(s/60); s=s%60; return m+'m '+(s<10?'0':'')+s+'s'; }
  function tick(){
    var el = document.getElementById('elapsed'); if(!el) return;
    if (_clockFrozen!=null){ el.textContent = fmt(_clockFrozen); return; }
    if (!_clockStart){ el.textContent = ''; return; }
    el.textContent = fmt(Date.now() - _clockStart);
  }
  function startClock(startMs){ _clockStart = startMs || Date.now(); _clockFrozen = null; if(_clockTimer)clearInterval(_clockTimer); _clockTimer = setInterval(tick, 500); tick(); }
  function freezeClock(ms){ _clockFrozen = ms; if(_clockTimer){clearInterval(_clockTimer);_clockTimer=null;} tick(); }

  function reveal(id){ var el=document.getElementById(id); if(el.classList.contains('hidden')){ el.classList.remove('hidden'); el.classList.add('reveal'); } }

  function showPreamble(text){
    reveal('sec-preamble');
    document.getElementById('preambleTxt').textContent = text;
    if (_fusionIdx == null) { setPhase('preamble'); setStatus('connecting'); }
  }

  function addPanelModel(id){
    if (!id || document.getElementById('m-'+id.replace(/[^a-z0-9]/gi,''))) return;
    reveal('sec-roster');
    setPhase('panel'); setStatus('deliberating');
    document.getElementById('rosterNote').textContent = panelCount + ' models deliberating in parallel';
    var m = modelMeta(id);
    var roster = document.getElementById('roster');
    var card = document.createElement('div');
    card.className = 'mcard';
    card.id = 'm-'+id.replace(/[^a-z0-9]/gi,'');
    card.innerHTML =
      '<div class="mrow">'
      + '<div class="avatar" style="background:'+avColor(m.cls)+'">'+esc(m.initial)+'</div>'
      + '<div class="mname"><b>'+esc(m.label)+'</b><span class="mono">'+esc(clean(id))+'</span></div>'
      + '</div>'
      + '<div class="mstate" style="color:'+avColor(m.cls)+'"><span class="thinking-dots"><i></i><i></i><i></i></span> <span class="ticker" dir="auto">deliberating</span><span class="tick-words"></span></div>'
      + '<div class="bar-wrap"><div class="bar" style="background:'+avColor(m.cls)+'"></div></div>'
      + _thinkRowHtml();
    roster.appendChild(card);
    _bindThinking(card, id);
    document.getElementById('rosterCount').textContent = roster.children.length;
    panelCount = roster.children.length;
    document.getElementById('rosterNote').textContent = panelCount + ' models deliberating in parallel';
  }

  var _live = {};
  function _liveFor(id){ return _live[id] || (_live[id] = {ans:'', think:'', streaming:false, rendered:false}); }
  function _cardFor(id){
    if (!id) return null;
    var sel = 'm-'+id.replace(/[^a-z0-9]/gi,'');
    var c = document.getElementById(sel);
    if (!c){ addPanelModel(id); c = document.getElementById(sel); }
    return c;
  }
  function _thinkRowHtml(){
    return '<div class="think-row"><span class="think-toggle"><span class="think-lbl">Thinking</span><span class="show-lbl">Show</span>'
      + '<svg class="chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M6 9l6 6 6-6"/></svg></span>'
      + '<button class="copy-btn think-copy" type="button" title="Copy the thinking" aria-label="Copy thinking">'+copyIcon()+'</button></div>'
      + '<div class="tbody"><div class="md tthink raw"></div></div>';
  }
  function _cpTail(s, n){
    var t = String(s).slice(-n);
    var c = t.charCodeAt(0);
    if (c >= 0xDC00 && c <= 0xDFFF) t = t.slice(1);
    return t;
  }
  function _thinkLabel(card, st){
    var l = card.querySelector('.think-lbl');
    if (l) l.textContent = 'Thinking · '+approxWords(st.think)+' words';
  }
  function _tickCard(card, st){
    var t = card.querySelector('.ticker'); if (!t) return;
    var src = st.ans || st.think;
    t.textContent = src ? _cpTail(src.replace(/\s+/g,' '), 90) : 'deliberating';
    t.scrollLeft = t.scrollWidth;
    var w = card.querySelector('.tick-words');
    if (w) w.textContent = src ? ' · '+(st.ans ? 'writing' : 'thinking')+' · '+approxWords(src)+' words' : '';
  }
  function _bindThinking(card, id){
    var row = card.querySelector('.think-row'); if (!row) return;
    var tog = row.querySelector('.think-toggle');
    if (tog) tog.addEventListener('click', function(e){
      e.stopPropagation();
      card.classList.toggle('thinking-open');
      var _sl = tog.querySelector('.show-lbl');
      if (_sl) _sl.textContent = card.classList.contains('thinking-open') ? 'Hide' : 'Show';
      var st = _liveFor(id);
      var body = card.querySelector('.tbody .tthink');
      if (card.classList.contains('thinking-open') && body && st.think){
        if (!st.rendered && !st.streaming){
          body.classList.remove('raw'); body.innerHTML = renderMarkdown(st.think); st.rendered = true;
        } else if (st.streaming && !body.lastChild){
          body.appendChild(document.createTextNode(st.think));
        }
      }
      reportHeight();
    });
    var cb = row.querySelector('.think-copy');
    if (cb) cb.addEventListener('click', function(e){
      e.stopPropagation();
      var st = _liveFor(id);
      if (writeClipboard(wrapHtml('<div>'+renderMarkdown(st.think)+'</div>'), st.think)) flashCopied(cb);
    });
  }
  function panelReasoningDelta(ev){
    var id = ev.model; if (!id) return;
    var st = _liveFor(id);
    st.streaming = true;
    st.think += (ev.delta||'');
    var card = _cardFor(id); if (!card) return;
    var row = card.querySelector('.think-row'); if (row) row.classList.add('on');
    _thinkLabel(card, st);
    if (card.classList.contains('thinking-open')){
      var body = card.querySelector('.tbody .tthink');
      if (body){
        if (!body.lastChild || body.lastChild.nodeType !== 3) body.appendChild(document.createTextNode(''));
        body.lastChild.appendData(ev.delta||'');
      }
    }
    if (!st.ans) _tickCard(card, st);
  }
  function panelAnswerDelta(ev){
    var id = ev.model; if (!id) return;
    var st = _liveFor(id);
    st.ans += (ev.delta||'');
    var card = _cardFor(id); if (!card) return;
    _tickCard(card, st);
  }

  function completePanelModel(ev){
    var id = ev.model; if (!id) return;
    var m = modelMeta(id);
    var st = _liveFor(id);
    st.streaming = false;
    st.rendered = false;
    if (ev.reasoning) st.think = ev.reasoning;
    recordPanel(id, ev.content, st.think);
    var card = document.getElementById('m-'+id.replace(/[^a-z0-9]/gi,''));
    if (!card) { addPanelModel(id); card = document.getElementById('m-'+id.replace(/[^a-z0-9]/gi,'')); }
    setPhase('answers');
    card.classList.add('answered');
    card.innerHTML =
      '<div class="mrow">'
      + '<div class="avatar" style="background:'+avColor(m.cls)+'">'+esc(m.initial)+'</div>'
      + '<div class="mname"><b>'+esc(m.label)+'</b><span class="mono">'+esc(clean(id))+'</span></div>'
      + '<button class="copy-btn" type="button" title="Copy this answer" aria-label="Copy answer">'+copyIcon()+'</button>'
      + '</div>'
      + '<div class="mstate ready"><svg class="check" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6L9 17l-5-5"/></svg> answer ready · '+approxWords(ev.content)+' words<div class="mstate-toggle"><span class="show-lbl">Show</span><svg class="chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M6 9l6 6 6-6"/></svg></div></div>'
      + _thinkRowHtml()
      + '<div class="mbody"><div class="md">'+renderMarkdown(ev.content)+'</div></div>';
    card.addEventListener('click', function(e){
      if (e.target.closest('a') || e.target.closest('.copy-btn') || e.target.closest('.think-row') || e.target.closest('.tbody')) return;
      card.classList.toggle('open');
      card.querySelector('.show-lbl').textContent = card.classList.contains('open') ? 'Hide' : 'Show';
      reportHeight();
    });
    var _cb = card.querySelector('.copy-btn:not(.think-copy)');
    if (_cb) _cb.addEventListener('click', function(e){
      e.stopPropagation();
      if (copyElement(card.querySelector('.mbody'), ev.content)) flashCopied(_cb);
    });
    _bindThinking(card, id);
    if (st.think){
      var _row = card.querySelector('.think-row');
      if (_row) _row.classList.add('on');
      _thinkLabel(card, st);
      if (card.classList.contains('thinking-open')){
        var _tb = card.querySelector('.tbody .tthink');
        if (_tb){ _tb.classList.remove('raw'); _tb.innerHTML = renderMarkdown(st.think); st.rendered = true; }
      }
    }
  }
  function approxWords(s){ var str=String(s), n=str.trim().split(/\s+/).filter(Boolean).length, est=Math.round(str.length/6); if (est>n*3) n=est; return n<10 ? n : Math.round(n/10)*10; }

  function _viewportHtml(stage){
    return '<div class="think-view" id="tv-'+stage+'">'
      + '<div class="tv-head"><span class="live-dot"></span>Live thinking'
      +   '<span class="tv-expand"><span class="tvx-lbl">Expand</span>'
      +   '<svg class="chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M6 9l6 6 6-6"/></svg></span></div>'
      + '<div class="tv-scroll"><div class="md"></div></div></div>';
  }
  function _bindViewport(stage){
    var v = document.getElementById('tv-'+stage); if (!v) return;
    var ex = v.querySelector('.tv-expand');
    if (ex) ex.addEventListener('click', function(){
      var open = v.classList.toggle('expanded');
      var l = ex.querySelector('.tvx-lbl'); if (l) l.textContent = open ? 'Collapse' : 'Expand';
      reportHeight();
    });
  }
  function _renderViewport(stage){
    _stageLast[stage] = Date.now();
    var v = document.getElementById('tv-'+stage); if (!v) return;
    var sc = v.querySelector('.tv-scroll'); if (!sc) return;
    var md = sc.querySelector('.md'); if (!md) return;
    var atBottom = (sc.scrollTop + sc.clientHeight >= sc.scrollHeight - 4);
    md.innerHTML = renderMarkdown(_stageThink[stage]);
    if (atBottom) sc.scrollTop = sc.scrollHeight;
  }
  function stageReasoningDelta(ev, stage){
    var d = ev.delta || ''; if (!d) return;
    _stageThink[stage] += d;
    if (!document.getElementById('tv-'+stage)) return;
    if (Date.now() - (_stageLast[stage]||0) >= 500) _renderViewport(stage);
    else if (!_stageTimer[stage]) _stageTimer[stage] = setTimeout(function(){ _stageTimer[stage] = 0; _renderViewport(stage); }, 500);
  }
  function buildThinkBlock(text){
    var wrap = document.createElement('div');
    wrap.className = 'think-block';
    wrap.innerHTML =
      '<div class="think-row on"><span class="think-toggle"><span class="think-lbl">Thinking · '+approxWords(text)+' words</span><span class="show-lbl">Show</span>'
      + '<svg class="chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M6 9l6 6 6-6"/></svg></span>'
      + '<button class="copy-btn think-copy" type="button" title="Copy the thinking" aria-label="Copy thinking">'+copyIcon()+'</button></div>'
      + '<div class="tbody"><div class="md tthink"></div></div>';
    var tog = wrap.querySelector('.think-toggle');
    var body = wrap.querySelector('.tbody .tthink');
    var sl = wrap.querySelector('.show-lbl');
    tog.addEventListener('click', function(){
      var open = wrap.classList.toggle('open');
      if (open && !body.innerHTML) body.innerHTML = renderMarkdown(text);
      if (sl) sl.textContent = open ? 'Hide' : 'Show';
      reportHeight();
    });
    var cb = wrap.querySelector('.think-copy');
    if (cb) cb.addEventListener('click', function(e){
      e.stopPropagation();
      if (writeClipboard(wrapHtml('<div>'+renderMarkdown(text)+'</div>'), text)) flashCopied(cb);
    });
    return wrap;
  }
  function finishStageThinking(container, text){
    if (!container || !text) return;
    var blk = buildThinkBlock(text);
    blk.className = 'think-block top';
    var head = container.querySelector('.an-head');
    if (head) container.insertBefore(blk, head.nextSibling);
    else container.insertBefore(blk, container.firstChild);
  }
  function finishSynthesisThinking(text){
    var area = document.getElementById('synthArea'); if (!area) return;
    area.innerHTML = '';
    if (text) area.appendChild(buildThinkBlock(text));
  }

  function judgeStarting(judgeId){
    reveal('sec-analysis');
    setPhase('judge'); setStatus('judging');
    var m = modelMeta(judgeId);
    document.getElementById('analysis').innerHTML =
      '<div class="loading" style="padding:16px 2px"><span class="spin"></span> '
      + esc(m.label)+' is weighing the '+panelCount+' answers — finding agreement, conflicts and gaps…</div>'
      + _viewportHtml('analysis');
    _bindViewport('analysis');
  }

  function ic(path,color){ return '<svg class="ic" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="color:'+color+'">'+path+'</svg>'; }

  function block(label,n,icon,content){
    return '<div class="an-sec"><div class="an-sec-h">'+icon+'<span class="lbl">'+esc(label)+'</span><span class="n">'+n+'</span></div>'+content+'</div>';
  }
  function empty(msg){ return '<div class="an-empty">'+esc(msg)+'</div>'; }
  function factIcon(small){ var d=small?'11':'10'; return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" style="width:'+d+'px;height:'+d+'px"><circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/></svg>'; }

  function renderAnalysis(a, judgeId){
    setPhase('judge');
    reveal('sec-analysis');
    var jm = modelMeta(judgeId||DATA.judge_model);
    var H = '';

    H += '<div class="an-head">'
       +   '<div class="gem"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l2.2 4.8L19 9l-3.6 3.3.9 5L12 14.8 7.7 17.3l.9-5L5 9l4.8-1.2z"/></svg></div>'
       +   '<div class="t"><b>The Judge\u2019s Analysis</b><span>How the '+panelCount+' answers compare — agreements, conflicts, gaps</span></div>'
       +   '<div class="an-judge"><span class="av">'+esc(jm.initial)+'</span>'+esc(jm.label)+'</div>'
       +   '<button class="copy-btn" id="copyAnalysisBtn" type="button" title="Copy the analysis" aria-label="Copy analysis">'+copyIcon()+'</button>'
       +   '<div class="an-toggle"><span class="ant-lbl">Hide</span><svg class="chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M6 9l6 6 6-6"/></svg></div>'
       + '</div>';

    var cons = (a.consensus||[]);
    var consH = cons.length
      ? '<div class="consensus">'+cons.map(function(c){
          return '<div class="cons-item"><svg class="dot" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6L9 17l-5-5"/></svg><div>'+inline(esc(c))+'</div></div>';
        }).join('')+'</div>'
      : empty('No consensus was produced.');
    H += block('Consensus', cons.length,
      ic('<path d="M9 11l3 3L22 4"/><path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11"/>','#16a34a'), consH);

    var contras = (a.contradictions||[]);
    var contraH;
    if (contras.length){
      contraH = '<div class="contra">'+contras.map(function(c){
        var stances = (c.stances||[]).map(function(s){
          if (s.model === 'evidence'){
            return '<div class="stance evidence"><div class="mchip"><span class="av">'+factIcon()+'</span><span class="nm">Fact-check</span></div>'
                 + '<div class="txt"><span class="fc-tag">'+factIcon(true)+' JUDGE EVIDENCE</span>'+inline(esc(s.stance||''))+'</div></div>';
          }
          var m = modelMeta(s.model);
          return '<div class="stance"><div class="mchip"><span class="av" style="background:'+avColor(m.cls)+'">'+esc(m.initial)+'</span><span class="nm">'+esc(m.label)+'</span></div>'
               + '<div class="txt">'+inline(esc(s.stance||''))+'</div></div>';
        }).join('');
        return '<div class="contra-card"><div class="contra-topic"><svg class="ic" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 8v5M12 16.5v.01"/></svg><span>'+inline(esc(c.topic||''))+'</span></div><div class="stances">'+stances+'</div></div>';
      }).join('')+'</div>';
    } else contraH = empty('No contradictions were produced.');
    H += block('Contradictions', contras.length,
      ic('<path d="M7 7l10 10M17 7L7 17"/>','var(--evidence)'), contraH);

    var cov = (a.partial_coverage||[]);
    var covH = cov.length
      ? '<div class="coverage">'+cov.map(function(p){
          var avs = (p.models||[]).map(function(id){ var m=modelMeta(id); return '<span class="cov-av" style="background:'+avColor(m.cls)+'" title="'+esc(m.label)+'">'+esc(m.initial)+'</span>'; }).join('');
          return '<div class="cov-item"><div class="cov-models">'+avs+'</div><div>'+inline(esc(p.point||''))+'</div></div>';
        }).join('')+'</div>'
      : empty('No partial coverage was produced.');
    H += block('Partial coverage', cov.length,
      ic('<path d="M12 2a10 10 0 1 0 10 10"/><path d="M12 2v10l7 4"/>','var(--m-kimi)'), covH);

    var ins = (a.unique_insights||[]);
    var insH = ins.length
      ? '<div class="insights">'+ins.map(function(u){
          var m = modelMeta(u.model);
          return '<div class="ins-item"><div class="mchip"><span class="av" style="background:'+avColor(m.cls)+'">'+esc(m.initial)+'</span><span class="nm">'+esc(m.label)+'</span></div><div>'+inline(esc(u.insight||''))+'</div></div>';
        }).join('')+'</div>'
      : empty('No unique insights were produced.');
    H += block('Unique insights', ins.length,
      ic('<path d="M9 18h6M10 22h4M12 2a7 7 0 0 0-4 12.7c.6.5 1 1.3 1 2.1h6c0-.8.4-1.6 1-2.1A7 7 0 0 0 12 2z"/>','var(--accent)'), insH);

    var blinds = (a.blind_spots||[]).filter(function(b){ return b && String(b).replace(/[^\w]/g,'').length > 1; });
    var blindH = blinds.length
      ? '<div class="blind">'+blinds.map(function(b){
          return '<div class="blind-item"><svg class="ic" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 9v4M12 17h.01"/><circle cx="12" cy="12" r="9"/></svg><div>'+inline(esc(b))+'</div></div>';
        }).join('')+'</div>'
      : empty('No blind spots were produced.');
    H += block('Blind spots', blinds.length,
      ic('<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z"/><path d="M4 4l16 16"/>','var(--text-muted)'), blindH);

    document.getElementById('analysis').innerHTML = H;
    _collected.analysis = a; _collected.judge = judgeId || _judge;
    var _ab = document.getElementById('copyAnalysisBtn');
    if (_ab) _ab.addEventListener('click', function(e){
      e.stopPropagation();
      if (writeClipboard(wrapHtml(analysisToHtml(a, judgeId)), analysisToText(a, judgeId))) flashCopied(_ab);
    });
    var _an = document.getElementById('analysis');
    if (_an) _an.classList.remove('collapsed');
    var _ah = _an ? _an.querySelector('.an-head') : null;
    if (_ah) _ah.addEventListener('click', function(e){
      if (e.target.closest('a') || e.target.closest('.copy-btn')) return;
      _an.classList.toggle('collapsed');
      var _lbl = _ah.querySelector('.ant-lbl');
      if (_lbl) _lbl.textContent = _an.classList.contains('collapsed') ? 'Show' : 'Hide';
      reportHeight();
    });
  }

  var finalBuf = ''; var _finalRaf = 0; var _hRaf = 0; var _frozenLen = 0; var _lastH = 0;
  function startFinal(judgeId){
    reveal('sec-final');
    setPhase('answer'); setStatus('writing');
    var m = modelMeta(judgeId||DATA.judge_model);
    document.getElementById('finalAv').textContent = m.initial;
    document.getElementById('finalAv').style.background = avColor(m.cls);
    document.getElementById('finalSub').textContent = 'written by '+m.label+' from the analysis';
    var _ss = document.getElementById('synthStatus'); if (_ss && _ss.parentNode) _ss.parentNode.removeChild(_ss);
    finalBuf = ''; _frozenLen = 0;
    var md = document.getElementById('finalMd');
    md.innerHTML = '<div id="finalFrozen"></div><div id="finalLive"></div>';
    document.getElementById('finalLive').classList.add('cursor');
  }
  function synthesisStarting(model){
    reveal('sec-final');
    setPhase('answer'); setStatus('writing');
    _synthModel = model;
    var m = modelMeta(model);
    document.getElementById('finalAv').textContent = m.initial;
    document.getElementById('finalAv').style.background = avColor(m.cls);
    document.getElementById('finalSub').textContent = 'written by '+m.label+' from the analysis';
    var area = document.getElementById('synthArea');
    if (area){
      area.innerHTML = '<div class="loading" id="synthStatus"><span class="spin"></span> '+esc(m.label)+' is writing the final answer…</div>'+_viewportHtml('synthesis');
      _bindViewport('synthesis');
    }
  }
  function _splitFrozen(buf, from){
    var n = buf.length, i = from, start = from;
    function lineEnd(p){ var nl = buf.indexOf('\n', p); return nl === -1 ? n : nl; }
    while (i < n){
      var le = lineEnd(i);
      var line = buf.slice(i, le);
      if (/^\s*```(\w*)\s*$/.test(line)){
        if (le >= n) break;
        var j = le + 1, closed = false;
        while (j < n){
          var le2 = lineEnd(j);
          if (le2 < n && /^\s*```\s*$/.test(buf.slice(j, le2))){
            var after = (le2 < n) ? le2 + 1 : n;
            start = after; i = after; closed = true; break;
          }
          if (le2 >= n) break;
          j = le2 + 1;
        }
        if (!closed) break;
        continue;
      }
      if (/^\s*$/.test(line)){
        var blankEnd = (le < n) ? le + 1 : n;
        start = blankEnd; i = blankEnd;
        continue;
      }
      if (le >= n) break;
      i = le + 1;
    }
    return start;
  }
  function _renderFinal(){
    _finalRaf = 0;
    if (!document.getElementById('finalFrozen') || !document.getElementById('finalLive')) return;
    var frozenEnd = _splitFrozen(finalBuf, _frozenLen);
    if (frozenEnd > _frozenLen){
      document.getElementById('finalFrozen').insertAdjacentHTML('beforeend', renderMarkdown(finalBuf.slice(_frozenLen, frozenEnd)));
      _frozenLen = frozenEnd;
    }
    document.getElementById('finalLive').innerHTML = renderMarkdown(finalBuf.slice(_frozenLen));
    reportHeight();
  }
  function appendFinal(delta){
    finalBuf += delta;
    if (!_finalRaf) _finalRaf = requestAnimationFrame(_renderFinal);
  }
  function endFinal(){
    if (_finalRaf){ cancelAnimationFrame(_finalRaf); _finalRaf = 0; }
    if (finalBuf.length > _frozenLen){
      document.getElementById('finalFrozen').insertAdjacentHTML('beforeend', renderMarkdown(finalBuf.slice(_frozenLen)));
      _frozenLen = finalBuf.length;
    }
    var live = document.getElementById('finalLive');
    if (live){ live.innerHTML = ''; live.classList.remove('cursor'); }
    reportHeight();
  }

  function renderFooter(u, model, elapsedSec){
    reveal('sec-footer');
    railAllDone(); setStatus('done');
    _collected.usage = u; _collected.model = model;
    var f = document.getElementById('footer');
    var cost = (u && typeof u.cost==='number') ? u.cost : 0;
    var tot = (u && u.total_tokens) || 0;
    var inp = (u && u.input_tokens) || 0;
    var out = (u && u.output_tokens) || 0;
    f.innerHTML =
      stat('Cost', '$'+cost.toFixed(4))
      + stat('Tokens', tot.toLocaleString(), inp.toLocaleString()+' in · '+out.toLocaleString()+' out')
      + stat('Models', _sawSynthesis ? (panelCount + ' + 1 + 1') : (panelCount + ' + 1'), _sawSynthesis ? 'panel + judge + synthesis' : 'panel + judge')
      + stat('Elapsed', (elapsedSec != null ? fmt(elapsedSec*1000) : '\u2014'), 'wall clock')
      + '<div class="cost-note">'+(_sawSynthesis ? 'Fusion made <b>'+(panelCount+2)+' model calls</b> to produce this answer.' : 'Fusion ran <b>'+(panelCount+1)+' models</b> to produce this answer.')+'</div>';
    document.getElementById('modelLine').textContent = clean(model||DATA.model);
  }
  function stat(k,v,sub){ return '<div class="stat"><div class="k">'+esc(k)+'</div><div class="v">'+esc(v)+(sub?' <small>'+esc(sub)+'</small>':'')+'</div></div>'; }

  var preambleBuf = '';
  var _judge = null;
  var _fusionIdx = null;
  var _finalStarted = false;
  var _sawSynthesis = false;
  var _synthModel = null;
  var _stageThink = {analysis:'', synthesis:''};
  var _stageTimer = {analysis:0, synthesis:0};
  var _stageLast = {analysis:0, synthesis:0};
  function isPreamble(idx){ return _fusionIdx == null || idx < _fusionIdx; }
  function ensureFinal(){ if (!_finalStarted){ _finalStarted = true; startFinal(_synthModel || _judge); } }

  function resetUI(){
    ['sec-preamble','sec-roster','sec-analysis','sec-final','sec-footer'].forEach(function(id){ document.getElementById(id).classList.add('hidden'); });
    document.getElementById('roster').innerHTML='';
    document.getElementById('analysis').innerHTML='<div class="loading"><span class="spin"></span> Judge is comparing the answers…</div>';
    document.getElementById('finalMd').innerHTML='';
    var _sa=document.getElementById('synthArea'); if(_sa) _sa.innerHTML='';
    document.getElementById('rosterCount').textContent='0';
    document.getElementById('elapsed').textContent='';
    PHASES.forEach(function(p){var el=document.querySelector('.step[data-k="'+p.key+'"]');el.classList.remove('done','active');});
    _sawSynthesis=false; _synthModel=null; _stageThink={analysis:'',synthesis:''};
    if(_stageTimer.analysis) clearTimeout(_stageTimer.analysis);
    if(_stageTimer.synthesis) clearTimeout(_stageTimer.synthesis);
    _stageTimer={analysis:0,synthesis:0}; _stageLast={analysis:0,synthesis:0};
  }

  function push(ev){
    if (!ev || typeof ev !== 'object' || !ev.type) return;
    switch (ev.type){
      case 'response.created':
      case 'response.in_progress':
        if (ev.response && ev.response.model) document.getElementById('modelLine').textContent = clean(ev.response.model);
        if (ev.type === 'response.created' && !_clockStart) startClock(ev.response && ev.response.created_at ? ev.response.created_at*1000 : Date.now());
        break;
      case 'response.output_item.added':
        if (ev.item && ev.item.type === 'openrouter:fusion') _fusionIdx = ev.output_index;
        else if (ev.item && ev.item.type === 'message' && !isPreamble(ev.output_index)) ensureFinal();
        break;
      case 'response.output_text.delta':
        if (isPreamble(ev.output_index)) { preambleBuf += (ev.delta||''); showPreamble(preambleBuf); }
        else { ensureFinal(); appendFinal(ev.delta||''); }
        break;
      case 'response.output_text.done':
        if (isPreamble(ev.output_index)) showPreamble(ev.text||'');
        else { ensureFinal(); if (!finalBuf) appendFinal(ev.text||''); endFinal();
          _collected.synthThink = ev.reasoning || _stageThink.synthesis;
          finishSynthesisThinking(_collected.synthThink); }
        break;
      case 'response.fusion_call.in_progress':
        reveal('sec-roster'); setPhase('panel'); setStatus('deliberating');
        document.getElementById('rosterNote').textContent = 'models thinking in parallel';
        break;
      case 'response.fusion_call.panel.added':          addPanelModel(ev.model); break;
      case 'response.fusion_call.panel.delta':          panelAnswerDelta(ev); break;
      case 'response.fusion_call.panel.reasoning.delta': panelReasoningDelta(ev); break;
      case 'response.fusion_call.panel.completed':      completePanelModel(ev); break;
      case 'response.fusion_call.analysis.in_progress': _judge = ev.judge_model; judgeStarting(ev.judge_model); break;
      case 'response.fusion_call.analysis.reasoning.delta':  stageReasoningDelta(ev, 'analysis'); break;
      case 'response.fusion_call.analysis.completed':
        renderAnalysis(ev.analysis, _judge);
        _collected.judgeThink = ev.reasoning || _stageThink.analysis;
        finishStageThinking(document.getElementById('analysis'), _collected.judgeThink);
        break;
      case 'response.fusion_call.synthesis.in_progress':     _sawSynthesis = true; synthesisStarting(ev.model); break;
      case 'response.fusion_call.synthesis.reasoning.delta': stageReasoningDelta(ev, 'synthesis'); break;
      case 'response.fusion_call.completed':            break;
      case 'response.incomplete':
      case 'response.done':
      case 'response.completed':
        if (ev.response){ endFinal(); var _el = (ev.response.elapsed_seconds!=null) ? ev.response.elapsed_seconds : (_clockStart ? (Date.now()-_clockStart)/1000 : 0); freezeClock(_el*1000); renderFooter(ev.response.usage, ev.response.model, _el); }
        break;
      
    }
    reportHeight();
  }

  window.FusionUI = {
    push: push,
    reset: function(){ _judge=null; _fusionIdx=null; _live={}; _finalStarted=false; preambleBuf=''; finalBuf=''; _frozenLen=0; _collected={panels:[],analysis:null,judge:null,usage:null,model:null}; resetUI(); }
  };

  var EVENTS = /*__FUSION_EVENTS_JSON__*/[];
  var _FUSION_FINAL = /*__FUSION_FINAL__*/false;
  try { EVENTS.forEach(function(ev){ try { window.FusionUI.push(ev); } catch(_e){} }); } catch(_e){}
  try { if (_FUSION_FINAL && EVENTS.length && _clockStart && _clockFrozen == null) { if (_clockTimer) { clearInterval(_clockTimer); _clockTimer = null; } _clockStart = 0; var _elx = document.getElementById('elapsed'); if (_elx) _elx.textContent = '—'; } } catch(_e){}
  (function fusionLiveSocket(){
    if (_FUSION_FINAL) return;
    var msgId = null;
    try {
      var host = window.frameElement;
      var wrap = host && host.closest && host.closest('[id^="message-"]');
      if (wrap) msgId = wrap.id.slice("message-".length);
    } catch(_e){}
    var origin = "";
    try { origin = parent.location.origin; } catch(_e){}
    if (!origin || window.origin !== origin) return;
    var idleTimer = null;
    var finished = false;
    var signInTries = 0;
    function connect(){
      if (typeof io === "undefined") return;
      try {
        var sock = io(origin, { reconnection: true, reconnectionDelay: 1000, reconnectionDelayMax: 5000, randomizationFactor: 0.5, path: "/ws/socket.io", transports: ["websocket", "polling"] });
        function reconnectSoon(){
          setTimeout(function(){ if (!finished && !sock.connected) sock.connect(); }, 3000);
        }
        function armIdle(){
          if (idleTimer) { clearTimeout(idleTimer); }
          idleTimer = setTimeout(function(){ try { sock.disconnect(); } catch(_e){} }, finished ? 15000 : 600000);
        }
        sock.on("connect", function(){
          armIdle();
          try {
            sock.emit("user-join", {}, function(me){
              if (me && me.id) { signInTries = 0; return; }
              signInTries += 1;
              sock.disconnect();
              if (signInTries < 10) reconnectSoon();
            });
          } catch(_e){}
        });
        sock.on("disconnect", function(reason){
          if (idleTimer) { clearTimeout(idleTimer); idleTimer = null; }
          if (reason === "io server disconnect") reconnectSoon();
        });
        sock.on("events", function(payload){
          try {
            if (!payload || typeof payload !== "object") return;
            if (msgId && payload.message_id && payload.message_id !== msgId) return;
            var d = payload.data;
            if (d && d.type === "fusion:event" && d.data && d.data.event) { if (d.data.event.type === "response.output_text.done") { finished = true; } armIdle(); window.FusionUI.push(d.data.event); }
          } catch(_e){}
        });
      } catch(_e){}
    }
    connect();
  })();
  
  function syncTheme(){
    try{
      var isDark = parent.document.documentElement.classList.contains('dark');
      document.documentElement.classList.toggle('dark', isDark);
    }catch(e){  }
  }
  syncTheme();
  try{
    new MutationObserver(syncTheme).observe(parent.document.documentElement, {attributes:true, attributeFilter:['class']});
  }catch(e){}

  function reportHeight(){
    if (_hRaf) return;
    _hRaf = requestAnimationFrame(function(){
      _hRaf = 0;
      try{
        var h = Math.max(document.body.scrollHeight, document.body.offsetHeight) + 1;
        if (h === _lastH) return;
        _lastH = h;
        parent.postMessage({type:'iframe:height', height:h}, '*');
      }catch(e){}
    });
  }
  reportHeight();
  try{ new MutationObserver(reportHeight).observe(document.body, {childList:true, subtree:true}); }catch(e){}
  window.addEventListener('resize', reportHeight);

  (function initCopyFinal(){
    var b = document.getElementById('copyFinalBtn');
    if (!b) return;
    b.addEventListener('click', function(){
      if (!finalBuf) return;
      if (writeClipboard(wrapHtml('<div>'+renderMarkdown(finalBuf)+'</div>'), finalBuf)) flashCopied(b);
    });
  })();
  (function initCopyAll(){
    var b = document.getElementById('copyAllBtn');
    if (!b) return;
    b.addEventListener('click', function(){
      var title = 'OpenRouter Fusion — deliberation';
      if (writeClipboard(wrapHtml('<h1>'+esc(title)+'</h1>'+buildAll('html')), '# '+title+'\n\n'+buildAll('text'))) flashCopied(b);
    });
  })();

})();
</script>
</body>
</html>
'''

_MARKER_RE = re.compile(
    r"/\*__FUSION_EVENTS_JSON__\*/\[\]"
    r"|/\*__FUSION_NAMES_JSON__\*/\{\}"
    r"|/\*__FUSION_FINAL__\*/false"
)
_MARKER_VALUES: dict[str, Callable[[str, str, bool], str]] = {
    "/*__FUSION_EVENTS_JSON__*/[]": lambda payload, _names, _final: payload,
    "/*__FUSION_NAMES_JSON__*/{}": lambda _payload, names, _final: names,
    "/*__FUSION_FINAL__*/false": lambda _payload, _names, final: "true" if final else "false",
}


_PANEL_DELTA_TYPES = (
    "response.fusion_call.panel.delta",
    "response.fusion_call.panel.reasoning.delta",
)
_PANEL_REASONING_BUF_CAP = 512 * 1024


@dataclass
class FusionDeliberationState:
    events: list[dict] = field(default_factory=list)
    fusion_index: int | None = None
    seen_roster: bool = False
    seen_analysis_started: bool = False
    seen_analysis_done: bool = False
    completed: bool = False
    panel_reasoning_buf: dict[str, str] = field(default_factory=dict)
    judge_reasoning_buf: str = ""
    synthesis_reasoning_buf: str = ""

    def record(self, event: dict) -> str | None:
        if not isinstance(event, dict):
            return None
        etype = event.get("type")
        if not isinstance(etype, str):
            return None

        if etype in _PANEL_DELTA_TYPES:
            if etype.endswith(".reasoning.delta"):
                model = event.get("model")
                delta = event.get("delta")
                if isinstance(model, str) and model and isinstance(delta, str) and delta:
                    existing = self.panel_reasoning_buf.get(model, "")
                    if len(existing) < _PANEL_REASONING_BUF_CAP:
                        room = _PANEL_REASONING_BUF_CAP - len(existing)
                        self.panel_reasoning_buf[model] = existing + delta[:room]
            return None

        if etype == "response.fusion_call.analysis.reasoning.delta":
            delta = event.get("delta")
            if isinstance(delta, str) and delta and len(self.judge_reasoning_buf) < _PANEL_REASONING_BUF_CAP:
                room = _PANEL_REASONING_BUF_CAP - len(self.judge_reasoning_buf)
                self.judge_reasoning_buf += delta[:room]
            return None

        if etype == "response.fusion_call.synthesis.reasoning.delta":
            delta = event.get("delta")
            if isinstance(delta, str) and delta and len(self.synthesis_reasoning_buf) < _PANEL_REASONING_BUF_CAP:
                room = _PANEL_REASONING_BUF_CAP - len(self.synthesis_reasoning_buf)
                self.synthesis_reasoning_buf += delta[:room]
            return None

        if etype == "response.fusion_call.synthesis.in_progress":
            self.events.append(event)
            return "synthesis_start"

        item = event.get("item")
        item_type = item.get("type") if isinstance(item, dict) else None

        if etype == "response.output_item.added":
            if item_type == "openrouter:fusion":
                if self.fusion_index is not None:
                    return None
                self.fusion_index = event.get("output_index")
                self.events.append(event)
                return "fusion_open"
            self.events.append(event)
            return None

        if etype == "response.output_item.done":
            if item_type != "openrouter:fusion":
                self.events.append(event)
            return None

        if etype == "response.fusion_call.in_progress":
            self.seen_roster = True
            self.events.append(event)
            return "roster"

        if etype == "response.fusion_call.panel.added":
            first = not self.seen_roster
            self.seen_roster = True
            self.events.append(event)
            return "roster" if first else "panels"

        if etype == "response.fusion_call.panel.completed":
            self.events.append(event)
            return "panels"

        if etype == "response.fusion_call.analysis.in_progress":
            self.seen_analysis_started = True
            self.events.append(event)
            return "analysis_start"

        if etype == "response.fusion_call.analysis.completed":
            self.seen_analysis_done = True
            self.events.append(event)
            return "analysis_done"

        if etype == "response.fusion_call.completed":
            self.events.append(event)
            return None

        if etype in ("response.completed", "response.done", "response.incomplete"):
            self.completed = True
            self.events.append(event)
            return "completed"

        if etype.startswith("response.output_text"):
            self.events.append(event)
            if (
                etype == "response.output_text.done"
                and self.fusion_index is not None
                and isinstance(event.get("output_index"), int)
                and event["output_index"] > self.fusion_index
            ):
                return "answer"
            return None

        if etype in ("response.created", "response.in_progress"):
            self.events.append(event)
            return None

        self.events.append(event)
        return None

    def augment_panel_completed(self, event: dict) -> dict:
        model = event.get("model") if isinstance(event, dict) else None
        buf = self.panel_reasoning_buf.get(model) if isinstance(model, str) else None
        if buf:
            return {**event, "reasoning": buf}
        return event

    def augment_analysis_completed(self, event: dict) -> dict:
        if self.judge_reasoning_buf and isinstance(event, dict):
            return {**event, "reasoning": self.judge_reasoning_buf}
        return event

    def augment_final_answer(self, event: dict) -> dict:
        if self.synthesis_reasoning_buf and isinstance(event, dict):
            return {**event, "reasoning": self.synthesis_reasoning_buf}
        return event

    def synthesize_missing_analysis(self) -> dict | None:
        if not self.seen_analysis_started or self.seen_analysis_done:
            return None
        synthetic = {
            "type": "response.fusion_call.analysis.completed",
            "output_index": self.fusion_index,
            "analysis": {
                "consensus": [],
                "contradictions": [],
                "partial_coverage": [],
                "unique_insights": [],
                "blind_spots": [],
            },
        }
        pos = next(
            (
                i
                for i in range(len(self.events) - 1, -1, -1)
                if isinstance(self.events[i], dict)
                and self.events[i].get("type") in ("response.completed", "response.done", "response.incomplete")
            ),
            len(self.events),
        )
        self.events.insert(pos, synthetic)
        self.seen_analysis_done = True
        return synthetic


class FusionDeltaBatcher:
    def __init__(self, *, max_chars: int = 512, max_age: float = 0.2) -> None:
        self._max_chars = max_chars
        self._max_age = max_age
        self._pending: dict[tuple[str, str], dict[str, Any]] = {}

    @staticmethod
    def _key(event: dict) -> tuple[str, str] | None:
        etype = event.get("type")
        model = event.get("model")
        if not isinstance(etype, str) or not isinstance(model, str) or not model:
            return None
        return (model, etype)

    @staticmethod
    def _batched(entry: dict[str, Any]) -> dict:
        return {**entry["template"], "delta": "".join(entry["parts"])}

    def add(self, event: dict, now: float | None = None) -> dict | None:
        if not isinstance(event, dict):
            return None
        key = self._key(event)
        delta = event.get("delta")
        if key is None or not isinstance(delta, str) or not delta:
            return None
        ts = time.monotonic() if now is None else now
        entry = self._pending.get(key)
        if entry is None:
            entry = {"template": event, "parts": [], "first_ts": ts, "chars": 0}
            self._pending[key] = entry
        entry["parts"].append(delta)
        entry["chars"] += len(delta)
        if entry["chars"] >= self._max_chars or (ts - entry["first_ts"]) >= self._max_age:
            del self._pending[key]
            return self._batched(entry)
        return None

    def flush_model(self, model: str) -> list[dict]:
        if not isinstance(model, str):
            return []
        flushed = [
            self._batched(entry) for key, entry in self._pending.items() if key[0] == model
        ]
        for key in [k for k in self._pending if k[0] == model]:
            del self._pending[key]
        return flushed

    def flush_all(self) -> list[dict]:
        flushed = [self._batched(entry) for entry in self._pending.values()]
        self._pending.clear()
        return flushed


def build_fusion_embed_html(
    state: FusionDeliberationState, model_names: dict[str, str] | None = None,
    *, final: bool = False,
) -> str:
    payload = (
        json.dumps(state.events, default=str)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    names_payload = (
        json.dumps(model_names or {}, default=str)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    return _MARKER_RE.sub(
        lambda m: _MARKER_VALUES[m.group(0)](payload, names_payload, final),
        _FUSION_TEMPLATE_HTML,
    )
