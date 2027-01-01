const {analyze}=require('../web/engine.js');
const rl=require('node:readline').createInterface({input:process.stdin,crlfDelay:Infinity});
rl.on('line',line=>console.log(JSON.stringify(analyze(JSON.parse(line)).map(x=>[x.start,x.end,x.label]))));
