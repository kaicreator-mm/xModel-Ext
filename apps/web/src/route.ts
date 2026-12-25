export const studioPages=["home","models","datasets","templates","plans","environments"] as const;
export type StudioPage=typeof studioPages[number] | "settings" | "legacy";
export type StudioRoute={page:StudioPage;project:string|null;legacyPage:string};

const legacyPages=new Set(["projects","models","data","generation","recipes","runs","evaluation","artifacts"]);
const legacyAliases:Record<string,string>={datasets:"data",templates:"recipes",plans:"runs",home:"projects"};

function clean(value:string|null){return value&&/^[A-Za-z0-9_-]{1,128}$/.test(value)?value:null}
function projectId(value:string|null){return value==="new"?null:clean(value)}
function page(value:string|null):StudioPage|null{
  if(!value)return null;
  if(value==="settings"||value==="legacy"||(studioPages as readonly string[]).includes(value))return value as StudioPage;
  return null;
}

export function parseStudioRoute(hash:string,search=""):StudioRoute{
  const query=new URLSearchParams(search);
  const parts=hash.replace(/^#\/?/,"").split("/").filter(Boolean);
  if(parts[0]==="projects"&&parts.length>=3){
    const target=page(parts[2]);
    if(target)return {page:target,project:projectId(parts[1]),legacyPage:"projects"};
  }
  if(parts[0]==="legacy"&&legacyPages.has(parts[1]))return {page:"legacy",project:clean(parts[2])??clean(query.get("project")),legacyPage:parts[1]};
  if(legacyPages.has(parts[0]))return {page:"legacy",project:clean(parts[1])??clean(query.get("project")),legacyPage:parts[0]};
  const requested=query.get("page");
  if(requested&&legacyPages.has(requested))return {page:"legacy",project:clean(query.get("project")),legacyPage:requested};
  const modern=page(requested);
  if(modern)return {page:modern,project:clean(query.get("project")),legacyPage:legacyAliases[modern]??"projects"};
  return {page:"home",project:clean(query.get("project")),legacyPage:"projects"};
}

export function studioHash(route:StudioRoute){
  if(route.page==="legacy")return `#/legacy/${route.legacyPage}${route.project?`/${route.project}`:""}`;
  return `#/projects/${route.project??"new"}/${route.page}`;
}
