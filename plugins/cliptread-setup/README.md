# cliptread-setup

ClipTread's own Claude Code plugin. It has no commands of its own: it declares
`agent-skills` as a dependency, so installing it also installs
[Addy Osmani's agent-skills](https://github.com/addyosmani/agent-skills) (MIT).
The repo root's `.claude-plugin/marketplace.json` lists both plugins; agent-skills
is fetched from its own repo, not copied here.

To add another plugin for both of us, list it in `marketplace.json` and add it to
`dependencies` in `.claude-plugin/plugin.json` here, then bump `version`.
