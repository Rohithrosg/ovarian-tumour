"""Browser USB link for the ONLINE app (Web Serial, Chrome or Edge).

The online app runs on a server, so Python cannot open the board's COM port. This small page piece
runs in the user's own browser instead: it opens the USB board (115200 baud), sends the same
one-line message the firmware already understands (LABEL,p,s) and shows the STATE reply.
The browser asks for permission once (the user picks the port). Research prototype.
Not a medical diagnosis.
"""
from __future__ import annotations

import json

_PAGE = """<!doctype html><meta charset="utf-8">
<style>
body{font:14px system-ui,sans-serif;margin:0;color:#0f172a}
button{padding:8px 14px;border:0;border-radius:8px;background:#2563eb;color:#fff;font-weight:600;cursor:pointer}
#st{margin-top:8px}.ok{color:#15803d}.bad{color:#b91c1c}.dot{display:inline-block;width:14px;height:14px;
border-radius:50%;vertical-align:middle;margin-right:6px;border:1px solid #94a3b8}
small{color:#64748b}
</style>
<div><button id="b">Connect ESP32 (USB)</button> <small id="h"></small></div>
<div id="st"><small>Send: <span id="m"></span></small></div>
<small>Research prototype. Not a medical diagnosis.</small>
<script>
const MSG = __MSG__ + "\\n", RUN = __RUN__;
const st = document.getElementById("st"), btn = document.getElementById("b");
const sleep = ms => new Promise(r => setTimeout(r, ms));
document.getElementById("m").textContent = MSG.trim();
function show(html){ st.innerHTML = html + '<br><small>Send: ' + MSG.trim() + '</small>'; }
async function run(port){
  try{
    show("Opening the board ...");
    await port.open({baudRate: 115200});
    await sleep(2500);                       // the ESP32 restarts when the port opens
    const w = port.writable.getWriter();
    await w.write(new TextEncoder().encode(MSG)); w.releaseLock();
    const rd = port.readable.getReader(), dec = new TextDecoder();
    let buf = "", line = null; const t0 = Date.now();
    while(!line && Date.now() - t0 < 4000){
      const r = await Promise.race([rd.read(), sleep(4000).then(() => ({timeout: true}))]);
      if(r.timeout || r.done) break;
      buf += dec.decode(r.value);
      line = buf.split(/\\r?\\n/).find(l => l.startsWith("STATE,") || l.startsWith("ERR,")) || null;
    }
    rd.releaseLock(); await port.close();
    if(line && line.startsWith("STATE,")){
      const f = line.split(","), c = "rgb(" + f[2] + "," + f[3] + "," + f[4] + ")";
      show('<span class="ok"><span class="dot" style="background:' + c + '"></span>Board replied: <b>' +
           f[1] + '</b>, LED ' + c + '. Beeps and screen are on the board.</span>');
    } else if(line){ show('<span class="bad">Board says: ' + line + '</span>'); }
    else { show('<span class="bad">No reply from the board. Check the cable and that the sketch is uploaded.</span>'); }
  }catch(e){ show('<span class="bad">Could not use the board: ' + e.message +
      '. Close Arduino Serial Monitor and other programs that use it.</span>'); try{await port.close()}catch(_){} }
}
(async () => {
  if(!("serial" in navigator)){
    btn.style.display = "none";
    show('<span class="bad">This browser cannot use USB. Open the app in Chrome or Edge.</span>'); return; }
  btn.onclick = async () => { try{ run(await navigator.serial.requestPort()); }catch(e){ show("No port chosen."); } };
  const known = await navigator.serial.getPorts();             // a board allowed before: no click needed
  if(known.length){ btn.textContent = "Send again (USB)"; btn.onclick = () => run(known[0]); run(known[0]); }
  else show("Click the button and choose the board (shown as CP210x or USB Serial).");
})();
</script>"""


def web_serial_html(label: str, p: float, s: float, run_id: int) -> str:
    msg = f"{label},{p:.3f},{s:.3f}"
    return _PAGE.replace("__MSG__", json.dumps(msg)).replace("__RUN__", str(int(run_id or 0)))
