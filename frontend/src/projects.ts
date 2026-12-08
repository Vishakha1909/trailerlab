const legacyProjectKey = 'trailerlab-project-id'
const savedProjectPrefix = 'trailerlab-saved-project:'
const validProjectId = /^[a-zA-Z0-9_-]{1,128}$/

export function currentProjectId() {
  const project = new URL(window.location.href).searchParams.get('project')
  return project && validProjectId.test(project) ? project : crypto.randomUUID()
}

export function projectUrl(id: string) {
  const url = new URL(window.location.href)
  url.searchParams.set('project', id)
  return url.href
}

export function readSavedProjects() {
  const storage = window.localStorage
  const projects = new Map<string, string>()
  const legacyProject = storage.getItem(legacyProjectKey)
  if (legacyProject && validProjectId.test(legacyProject)) projects.set(legacyProject, 'Previous studio project')
  for (let index = 0; index < storage.length; index += 1) {
    const key = storage.key(index)
    if (!key?.startsWith(savedProjectPrefix)) continue
    const id = key.slice(savedProjectPrefix.length)
    const name = storage.getItem(key)
    if (validProjectId.test(id) && name) projects.set(id, name)
  }
  return [...projects.entries()].map(([id, name]) => ({ id, name }))
}

export function rememberProject(id: string, name: string) {
  const key = savedProjectPrefix + id
  if (!window.localStorage.getItem(key)) window.localStorage.setItem(key, name)
  return readSavedProjects()
}
