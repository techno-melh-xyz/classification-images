importScripts('core.js');
onmessage=({data:{buffer,manifest,options}})=>{try{const result=Core.train(new Int8Array(buffer),manifest,options,point=>postMessage({type:'epoch',point}));postMessage({type:'done',result});}catch(e){postMessage({type:'error',message:e.message});}};
