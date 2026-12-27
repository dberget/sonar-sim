const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm')
let s=fs.readFileSync(__dirname+'/survey.html','utf8').split('<script>')[1].split('</script>')[0]
const elements={}
const getElementById=id=>elements[id]??={style:{},dataset:{},setAttribute(k,v){this[k]=v},getBoundingClientRect(){return {width:420,height:280,top:0,left:0}}}
vm.runInNewContext(s,{atob,document:{getElementById}})
assert.match(elements.value.textContent,/ft/)
elements.fit.onclick()
assert.equal(elements.fit['aria-pressed'],true)
elements.zoom.onclick()
assert.equal(elements.chart.style.width,'300%')
elements.zoom.onclick()
elements.map.onclick({clientX:0,clientY:0})
assert.equal(elements.source.textContent,'No sounding here')
elements.ac.onclick()
assert.equal(elements.ac['aria-pressed'],true)
console.log('Preview smoke test passed')
