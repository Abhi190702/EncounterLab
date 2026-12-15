// Standalone unit test of our coordinate drawing and playback code with an in-memory canvas stub.
const vm = require("node:vm");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const html = fs.readFileSync("src/encounterlab/player.py", "utf8");
const source = html.split("<script>")[1].split("</script>")[0];
for (const n of [61, 91]) {
  let tick = null, drawn = 0;
  const ctx = {clearRect(){},fillRect(){},beginPath(){},moveTo(){},lineTo(){},stroke(){},arc(x,y){
    assert(Number.isFinite(x) && Number.isFinite(y)); drawn++;
  },fill(){},fillText(){}};
  const nodes = {canvas:{getContext(){return ctx}},input:{},span:{},output:{}};
  const buttons = [{},{},{},{}];
  const panel = {isConnected:true,querySelector:k=>nodes[k],querySelectorAll:()=>buttons};
  const points = Array.from({length:7},(_,i)=>i?[10*i,15*i]:[null,null]);
  const payload = {p:Array(n).fill([points,points]),y:Array(n).fill(3),k:90};
  if(n>61) payload.y[61]=1;
  vm.runInNewContext(source.replace("PAYLOAD",JSON.stringify(payload)),{
    document:{getElementById:()=>panel}, setInterval:f=>{tick=f},clearInterval:()=>{tick=null}
  });
  assert.equal(drawn,12);
  assert.equal(nodes.input.value,60);
  buttons[2].onclick();
  assert.equal(nodes.input.value,n===61?60:61);
  assert.equal(nodes.span.textContent,n===61?"Other":"Investigation");
  buttons[3].onclick();
  assert.equal(nodes.input.value,0);
  buttons[0].onclick(); tick(); buttons[1].onclick();
  assert.equal(tick,null);
  assert.equal(nodes.input.value,1);
  nodes.input.value=23; nodes.input.oninput();
  assert.match(nodes.output.textContent,/Frame 53/);
  buttons[0].onclick();
  for(let i=0; i<=n && tick; i++) tick();
  assert.equal(nodes.input.value,n-1);
  assert.equal(tick,null);
}
console.log("Forecast and review drawing, timeline, pause, play, step, slider and cutoff boundaries passed.");
