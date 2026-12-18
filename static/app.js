const $=id=>document.getElementById(id);let activeId=null,selectedImage=null,selectedImageUrl=null,busy=false,chatImageUrls=[];
function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function format(s){let x=esc(s);x=x.replace(/\*\*(.*?)\*\*/g,'<strong>$1</strong>').replace(/\*(.*?)\*/g,'<em>$1</em>').replace(/`([^`]+)`/g,'<code>$1</code>').replace(/^### (.+)$/gm,'<h3>$1</h3>').replace(/^## (.+)$/gm,'<h2>$1</h2>').replace(/^# (.+)$/gm,'<h2>$1</h2>').replace(/^- (.+)$/gm,'• $1');return x.split(/\n{2,}/).map(p=>p.startsWith('<h')?p:'<p>'+p.replace(/\n/g,'<br>')+'</p>').join('');}
function releaseChatImageUrls(){chatImageUrls.forEach(url=>URL.revokeObjectURL(url));chatImageUrls=[];}
function addMessage(role,text,imageUrl=null,messageId=null){const el=document.createElement('div');el.className='message '+role;el.dataset.messageId=messageId||'';el.innerHTML='<div class="avatar">'+(role==='assistant'?'Q':'YOU')+'</div><div class="bubble"><div class="message-content">'+format(text)+'</div>'+(imageUrl?'<img class="chat-image" alt="Attached image">':'')+(role==='user'&&messageId?'<div class="message-tools"><button class="edit-message" type="button">Edit & regenerate</button></div>':'')+'</div>';if(imageUrl)el.querySelector('.chat-image').src=imageUrl;if(role==='user'&&messageId)el.querySelector('.edit-message').onclick=()=>beginEdit(el,text);$('messages').appendChild(el);$('chat-scroll').scrollTop=$('chat-scroll').scrollHeight;return el;}
function beginEdit(el,original){
 if(busy||el.querySelector('.edit-area'))return;
 const box=el.querySelector('.bubble');
 box.querySelector('.message-content').classList.add('hidden');
 const tools=box.querySelector('.message-tools');
 if(tools)tools.classList.add('hidden');
 const area=document.createElement('textarea');area.className='edit-area';area.value=original;
 const actions=document.createElement('div');actions.className='edit-actions';
 const save=document.createElement('button');save.textContent='Save & regenerate';save.className='edit-save';
 const cancel=document.createElement('button');cancel.textContent='Cancel';cancel.className='edit-cancel';
 actions.append(save,cancel);box.append(area,actions);area.focus();area.setSelectionRange(area.value.length,area.value.length);
 cancel.onclick=()=>{area.remove();actions.remove();box.querySelector('.message-content').classList.remove('hidden');if(tools)tools.classList.remove('hidden');};
 save.onclick=async()=>{
  const content=area.value.trim();if(!content){alert('Message cannot be empty.');return;}
  if(!confirm('Editing this message will permanently delete all later messages in this conversation and regenerate the reply. Continue?'))return;
  save.disabled=true;cancel.disabled=true;
  // Optimistically roll back the visible conversation immediately.
  let next=el.nextElementSibling;while(next){const remove=next;next=next.nextElementSibling;remove.remove();}
  const messageContent=box.querySelector('.message-content');messageContent.innerHTML=format(content);messageContent.classList.remove('hidden');
  area.remove();actions.remove();if(tools)tools.classList.remove('hidden');
  setBusy(true);
  const assistant=addMessage('assistant','');try{const result=await streamApi('/api/messages/'+el.dataset.messageId+'/edit',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({content})},assistant);await openChat(activeId);if(result.stopped&&!result.reply)addMessage('assistant','Generation stopped.');}
  catch(e){try{await openChat(activeId);}catch(reloadError){console.error('Could not reload conversation after edit failure:',reloadError);}alert(e.message);}
  finally{setBusy(false);}
 };
}
function setBusy(v){busy=v;$('send-button').classList.toggle('hidden',v);$('stop-button').classList.toggle('hidden',!v);$('message-input').disabled=false;$('thinking').classList.toggle('hidden',!v);}
async function api(url,opt={}){const r=await fetch(url,opt);const d=await r.json();if(!r.ok){const e=new Error(d.error||'Request failed');Object.assign(e,d);throw e;}return d;}
async function streamApi(url,opt,assistantElement){
 const response=await fetch(url,opt);
 if(!response.ok){let detail={};try{detail=await response.json();}catch{}const error=new Error(detail.error||('Request failed ('+response.status+')'));Object.assign(error,detail);throw error;}
 if(!response.body)throw new Error('This browser does not support response streaming.');
 const reader=response.body.getReader(),decoder=new TextDecoder();let pending='',answer='',result={};
 const content=assistantElement.querySelector('.message-content');
 try{
  while(true){
   const part=await reader.read();if(part.done)break;
   pending+=decoder.decode(part.value,{stream:true});
   const lines=pending.split('\n');pending=lines.pop();
   for(const line of lines){
    if(!line.trim())continue;
    const event=JSON.parse(line);
    if(event.type==='token'){answer+=event.text;content.innerHTML=format(answer);$('chat-scroll').scrollTop=$('chat-scroll').scrollHeight;}
    else if(event.type==='done')result=event;
    else if(event.type==='error')throw new Error(event.error||'Generation failed.');
   }
  }
  pending+=decoder.decode();
  if(pending.trim()){
   const event=JSON.parse(pending);
   if(event.type==='done')result=event;
   else if(event.type==='error')throw new Error(event.error||'Generation failed.');
   else if(event.type==='token'){answer+=event.text;content.innerHTML=format(answer);}
  }
 }catch(error){try{await reader.cancel();}catch{}throw error;}
 return result;
}
async function refresh(){const rows=await api('/api/conversations');$('conversation-list').innerHTML='';rows.forEach(c=>{const b=document.createElement('button');b.className='conversation-item'+(c.id===activeId?' active':'');b.innerHTML='<span class="conv-title">'+esc(c.title)+'</span>';b.title=c.title;b.onclick=()=>openChat(c.id);$('conversation-list').appendChild(b);});return rows;}
async function newChat(){const d=await api('/api/conversations',{method:'POST'});await openChat(d.id);}
async function openChat(id){activeId=id;const [rows,msgs]=await Promise.all([api('/api/conversations'),api('/api/conversations/'+id+'/messages')]);const c=rows.find(x=>x.id===id);$('active-title').textContent=c?c.title:'Conversation';releaseChatImageUrls();$('messages').innerHTML='';$('welcome').classList.toggle('hidden',msgs.length>0);msgs.forEach(m=>addMessage(m.role,m.content,m.image_url,m.id));await refresh();$('chat-scroll').scrollTop=$('chat-scroll').scrollHeight;}
function clearImage(){selectedImage=null;$('image-input').value='';if(selectedImageUrl){URL.revokeObjectURL(selectedImageUrl);selectedImageUrl=null;}$('attachment-image-preview').removeAttribute('src');$('attachment-preview').classList.add('hidden');}
async function send(){if(busy)return;const prompt=$('message-input').value.trim();if(!prompt&&!selectedImage)return;if(!activeId)await newChat();const form=new FormData();form.append('conversation_id',activeId);form.append('message',prompt);if(selectedImage)form.append('image',selectedImage);$('message-input').value='';$('message-input').style.height='auto';$('welcome').classList.add('hidden');let chatPreviewUrl=null;if(selectedImage){chatPreviewUrl=URL.createObjectURL(selectedImage);chatImageUrls.push(chatPreviewUrl);}addMessage('user',prompt||'Please analyse this image.',chatPreviewUrl);clearImage();setBusy(true);const assistant=addMessage('assistant','');try{const result=await streamApi('/api/chat',{method:'POST',body:form},assistant);await openChat(activeId);if(result.stopped&&!result.reply)addMessage('assistant','Generation stopped.');}catch(e){addMessage('assistant','I could not complete that request.\\n\\n'+e.message);try{await openChat(activeId);}catch(reloadError){console.error('Could not reload conversation after send failure:',reloadError);}}finally{setBusy(false);$('message-input').focus();}}
$('stop-button').onclick=async()=>{if(!busy||!activeId)return;$('stop-button').disabled=true;$('stop-button').textContent='Stopping…';try{await api('/api/stop/'+activeId,{method:'POST'});}catch(e){console.warn('Stop request:',e.message);}finally{$('stop-button').disabled=false;$('stop-button').innerHTML='Stop <b>■</b>';}};
$('new-chat').onclick=newChat;$('chat-form').onsubmit=e=>{e.preventDefault();send();};$('message-input').onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();if(!busy)send();}};$('message-input').oninput=()=>{$('message-input').style.height='auto';$('message-input').style.height=Math.min($('message-input').scrollHeight,180)+'px';};
$('image-input').onchange=e=>{const file=e.target.files[0]||null;if(selectedImageUrl){URL.revokeObjectURL(selectedImageUrl);selectedImageUrl=null;}selectedImage=file;if(selectedImage){selectedImageUrl=URL.createObjectURL(selectedImage);$('attachment-image-preview').src=selectedImageUrl;$('attachment-name').textContent=selectedImage.name+' · '+(selectedImage.size/1024/1024).toFixed(2)+' MB';$('attachment-preview').classList.remove('hidden');}else clearImage();};$('remove-image').onclick=clearImage;
$('rename-chat').onclick=async()=>{if(!activeId)return;const title=prompt('Rename conversation:',$('active-title').textContent);if(!title||!title.trim())return;try{await api('/api/conversations/'+activeId,{method:'PATCH',headers:{'Content-Type':'application/json'},body:JSON.stringify({title:title.trim()})});$('active-title').textContent=title.trim();await refresh();}catch(e){alert(e.message);}};
$('delete-chat').onclick=async()=>{if(!activeId||!confirm('Delete this conversation and its retained messages?'))return;await api('/api/conversations/'+activeId,{method:'DELETE'});activeId=null;releaseChatImageUrls();$('messages').innerHTML='';$('active-title').textContent='New conversation';$('welcome').classList.remove('hidden');clearImage();await refresh();};
document.querySelectorAll('.starter').forEach(b=>b.onclick=()=>{$('message-input').value=b.dataset.prompt;$('message-input').focus();});
(async()=>{try{const s=await api('/api/status');if(Number.isInteger(s.history_turn_limit))$('history-limit').textContent=String(s.history_turn_limit);if(s.model_loaded){$('status-dot').classList.add('ready');$('status-text').textContent='Local model · loaded';}const rows=await refresh();if(rows.length)await openChat(rows[0].id);}catch(e){$('status-text').textContent='Server status unavailable';}})();
$('active-title').ondblclick=async()=>{if(!activeId)return;const current=$('active-title').textContent;const title=prompt('Rename conversation:',current);if(!title||!title.trim())return;try{await api('/api/conversations/'+activeId,{method:'PATCH',headers:{'Content-Type':'application/json'},body:JSON.stringify({title:title.trim()})});$('active-title').textContent=title.trim();await refresh();}catch(e){alert(e.message);}};
