# 知路教育平台动态 Skills 文档

知路教育辅导平台启动时会从 `ECHOMIND_SKILLS_DIR`（默认 `skills/`）加载动态 Skills，并在请求匹配对应教育 Agent 与关键词时实时注入 system prompt。修改后支持通过 `POST /skills/reload` 零重启热加载。

当前内置 6 大教育动态 Skills：

```text
skills/general_tutoring/SKILL.md       # GeneralAgent：学习导诊、学情收集与安全边界
skills/knowledge_qa/SKILL.md           # KnowledgeQAAgent：五步概念讲解、公式推导与对比辨析
skills/homework_tutoring/SKILL.md      # HomeworkTutorAgent：苏格拉底分步启发、错因归类与学术诚信
skills/study_planning/SKILL.md         # StudyPlanAgent：分阶段学习计划与艾宾浩斯遗忘曲线复习
skills/exam_consultation/SKILL.md      # ExamConsultAgent：考纲分值解析、备考策略与官方合规边界
skills/course_recommendation/SKILL.md  # CourseRecommendAgent：按基础分层选课与四阶段学习路径
```

## Skill 文件格式

每个 Skill 独立存放于 `skills/<skill_name>/SKILL.md`，顶部使用轻量 front matter：

```markdown
---
name: 知识点答疑教学规范
description: 适用于知路 KnowledgeQAAgent 的概念讲解、公式推导、对比辨析与易错提醒教学范式
keywords: 什么是,概念,原理,公式,推导,区别
agents: knowledge_qa
enabled: true
---
```

## 热加载与状态查看

```bash
curl http://localhost:8000/skills
curl -X POST http://localhost:8000/skills/reload
```
