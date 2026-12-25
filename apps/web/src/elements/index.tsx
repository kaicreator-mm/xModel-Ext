import {useEffect, useRef, useState, type ReactNode, type RefObject} from "react";
import {mountChat, mountDag, mountList, type DeHandle, type DeMessage, type DeRow, type DeTask} from "./vendor/browser.mjs";

function useElement<T>(factory:(host:HTMLElement)=>DeHandle<T>, value:T, resetKey=""){
  const host=useRef<HTMLDivElement>(null);
  const handle=useRef<DeHandle<T>|null>(null);
  const factoryRef=useRef(factory);
  const [failed,setFailed]=useState(false);
  factoryRef.current=factory;
  useEffect(()=>{
    if(!host.current)return;
    setFailed(false);
    try{handle.current=factoryRef.current(host.current)}catch{setFailed(true)}
    return()=>{handle.current?.destroy();handle.current=null};
  },[resetKey]);
  useEffect(()=>{handle.current?.update(value)},[value]);
  return {host,failed};
}

function Fallback({failed,children}:{failed:boolean;children:ReactNode}){
  return failed?<div role="status" className="element-fallback">Element 挂载失败，已保留只读内容。{children}</div>:null;
}

export function ElementList({title,columns,rows,labels,onOpen}:{title:string;columns:string[];rows:DeRow[];labels?:Record<string,string>;onOpen?:(id:string)=>void}){
  const open=useRef(onOpen);open.current=onOpen;
  const {host,failed}=useElement<DeRow[]>((node)=>mountList(node,{title,columns,rows,labels,onOpen:onOpen?(id)=>open.current?.(id):undefined}),rows);
  return <><div ref={host} hidden={failed}/><Fallback failed={failed}><ul>{rows.map(row=><li key={row.id}>{Object.values(row).slice(1).join(" · ")}</li>)}</ul></Fallback></>;
}

export function ElementChat({title,messages,onSend}:{title:string;messages:DeMessage[];onSend?:(text:string,context:{signal:AbortSignal})=>Promise<DeMessage[]>}){
  const send=useRef(onSend);send.current=onSend;
  const {host,failed}=useElement<DeMessage[]>((node)=>mountChat(node,{title,messages,onSend:onSend?(text,context)=>send.current!(text,context):undefined}),messages,onSend?"write":"readonly");
  return <><div ref={host} hidden={failed}/><Fallback failed={failed}><ol>{messages.map(message=><li key={message.id}>{message.role}: {message.text}</li>)}</ol></Fallback></>;
}

export function ElementDag({title,tasks,onSelect}:{title:string;tasks:DeTask[];onSelect?:(id:string)=>void}){
  const select=useRef(onSelect);select.current=onSelect;
  const {host,failed}=useElement<DeTask[]>((node)=>mountDag(node,{title,tasks,onSelect:onSelect?(id)=>select.current?.(id):undefined}),tasks);
  return <><div ref={host} hidden={failed}/><Fallback failed={failed}><ol>{tasks.map(task=><li key={task.id}>{task.id} · {task.label} · {task.status}</li>)}</ol></Fallback></>;
}

export type {DeMessage,DeRow,DeTask};
export type ElementHostRef=RefObject<HTMLDivElement|null>;
