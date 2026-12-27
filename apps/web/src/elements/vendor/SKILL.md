# UI elements · Browser + headless
Use ui.chat.page, ui.dag.page and ui.list.page with de describe for the exact JSON model. In a browser import mountChat, mountDag, mountList from @kaicreator/de-ui/browser. Use a dedicated div per view, call destroy on unmount. Shadow DOM isolates styles. Supply --de-accent and --de-height via the host. Labels in this release are Chinese.

- mountChat(div,{title,messages,onSend}) searches locally. onSend(text,{signal}) must resolve to a nonempty batch of committed {id,role,text} messages with unique IDs. Missing callback means read only. Own persistence, retries, request IDs and transport outside the UI. update(messages) replaces history, returning false while sending.
- mountDag(div,{title,tasks,onSelect}) renders layered dependencies with task selection. update(tasks) replaces the graph. Normalize unresolved or cross-version edges before calling. No mutation of task state. Intended for small and medium graphs.
- mountList(div,{title,columns,labels,rows,size,onOpen}) searches visible columns, sorts and pages locally. Use distinct string row IDs. update(rows) preserves filter and clamps page. Provide only fields the viewer may read. No server query.
- For React, mount inside useEffect on a ref, keep the returned handle, use update for data and destroy in cleanup. Do not bind HTML from a model.
