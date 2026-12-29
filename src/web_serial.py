"""Browser USB link for the ONLINE app (Web Serial, Chrome or Edge).

The online app runs on a server, so Python cannot open the board's COM port. This small page piece
runs in the user's own browser instead: it opens the USB board (115200 baud), sends the same
one-line message the firmware already understands (LABEL,p,s) and shows the STATE reply.
The browser asks for permission once (the user picks the port). Research prototype.
Not a medical diagnosis.
"""
from __future__ import annotations

import json

_PAGE = r"""<!doctype html><meta charset="utf-8">
<style>
body{font:14px system-ui,sans-serif;margin:0;color:#0f172a}
button{padding:8px 14px;border:0;border-radius:8px;background:#2563eb;color:#fff;font-weight:600;cursor:pointer}
#st{margin-top:8px}.ok{color:#15803d}.bad{color:#b91c1c}.dot{display:inline-block;width:14px;height:14px;
border-radius:50%;vertical-align:middle;margin-right:6px;border:1px solid #94a3b8}
small{color:#64748b}
</style>
<div><button id="b">Connect ESP32 (USB)</button> <small id="h"></small></div>
<div id="st"></div>
<small>Research prototype. Not a medical diagnosis.</small>
<script>
// This page never changes between runs, so it stays loaded and the USB port stays OPEN
// (closing or reopening the port restarts the ESP32 and the screen falls back to "waiting").
// The app puts the newest message in a hidden element of the main page; this page polls it.
const st = document.getElementById("st"), btn = document.getElementById("b");
const sleep = ms => new Promise(r => setTimeout(r, ms));
let port = null, reader = null, buf = "", lastRun = null, busy = false;
function show(html){ st.innerHTML = html; }
function wanted(){
  try{ const e = window.parent.document.getElementById("ov-msg");
       return e ? {msg: e.dataset.msg, run: e.dataset.run} : null; }catch(_){ return null; }
}
async function pump(){                              // keep reading so replies never pile up
  while(port && port.readable){
    reader = port.readable.getReader();
    try{ for(;;){ const r = await reader.read(); if(r.done) break; buf += new TextDecoder().decode(r.value); } }
    catch(_){} finally{ try{ reader.releaseLock(); }catch(_){} }
    await sleep(100);
  }
}
async function openPort(p){
  port = p; await port.open({baudRate: 115200});
  try{ await port.setSignals({dataTerminalReady: false, requestToSend: false}); }catch(_){}
  show("Starting the board ..."); pump(); await sleep(2500);          // it restarts once when opened
  btn.textContent = "Board connected"; btn.disabled = true;
}
async function send(w){
  busy = true; buf = "";
  try{
    const wr = port.writable.getWriter();
    await wr.write(new TextEncoder().encode(w.msg + "\n")); wr.releaseLock();
    let line = null; const t0 = Date.now();
    while(!line && Date.now() - t0 < 4000){
      await sleep(100);
      line = buf.split(/\r?\n/).find(l => l.startsWith("STATE,") || l.startsWith("ERR,")) || null;
    }
    if(line && line.startsWith("STATE,")){
      const f = line.split(","), c = "rgb(" + f[2] + "," + f[3] + "," + f[4] + ")";
      show('<span class="ok"><span class="dot" style="background:' + c + '"></span>Board replied: <b>' + f[1] +
           '</b>, LED ' + c + '. Screen, LED and beeps are on the board.</span><br><small>Sent: ' + w.msg + '</small>');
    } else if(line){ show('<span class="bad">Board says: ' + line + '</span>'); }
    else { show('<span class="bad">No reply from the board. Check the cable and that the sketch is uploaded.</span>'); }
  }catch(e){ show('<span class="bad">Could not send: ' + e.message + '</span>'); }
  busy = false;
}
async function tick(){
  if(!port || busy) return;
  const w = wanted();
  if(w && w.run !== lastRun){ lastRun = w.run; await send(w); }
}
(async () => {
  if(!("serial" in navigator)){
    btn.style.display = "none";
    show('<span class="bad">This browser cannot use USB. Open the app in Chrome or Edge.</span>'); return; }
  btn.onclick = async () => {
    try{ await openPort(await navigator.serial.requestPort()); }
    catch(e){ show('<span class="bad">' + (e.name === "NotFoundError" ? "No port chosen." :
      "Could not open the board: " + e.message + ". Close Arduino Serial Monitor and other programs that use it.") + '</span>');
      port = null; }
  };
  try{
    const known = await navigator.serial.getPorts();           // a board allowed before: no click needed
    if(known.length){ await openPort(known[0]); }
    else show("Click the button once and choose the board (shown as CP210x or USB Serial). After that it connects by itself.");
  }catch(e){ show('<span class="bad">Could not open the board: ' + e.message + '</span>'); port = null; }
  setInterval(tick, 400);
})();
</script>"""


def web_serial_html() -> str:
    return _PAGE


def message_html(label: str, p: float, s: float, run_id) -> str:
    """Hidden element of the main page that the USB page polls. A new run_id means: send again."""
    msg = f"{label},{p:.3f},{s:.3f}"
    return (f'<div id="ov-msg" data-msg="{msg}" data-run="{int(run_id or 0)}:{msg}" '
            f'style="display:none"></div>')
