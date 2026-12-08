"""Labelled samples for tuning and regression-testing the heuristic AI checker.

AI samples imitate typical 2024-2026 chatbot output (clean, cliche-light prose included).
Human samples cover casual, formal, resume and technical writing so false positives show up.
"""

AI_SAMPLES = {
    "ai_plain_essay": (
        "Artificial intelligence is changing how companies build software. Teams now use AI tools to write code, "
        "test features, and review changes. These tools help developers work faster and make fewer mistakes. "
        "However, they also create new challenges for security and quality. Companies need clear rules for how AI "
        "tools are used. Training is important so that developers understand the limits of these tools. With the "
        "right approach, AI can make software teams more productive."
    ),
    "ai_resume_summary": (
        "Results-driven software engineer with over five years of experience designing and delivering scalable web "
        "applications. Proven track record of leading cross-functional teams to deliver high-quality solutions on "
        "time. Adept at leveraging modern technologies to streamline processes and enhance user experience. Passionate "
        "about continuous learning and collaborating with stakeholders to drive business growth. Strong communication "
        "skills and a detail-oriented approach to problem-solving."
    ),
    "ai_resume_bullets": (
        "Spearheaded the development of a robust payment platform, ensuring seamless integration with third-party "
        "services.\nCollaborated with cross-functional teams to define requirements and deliver innovative "
        "solutions.\nOptimized database queries, resulting in significant improvements in application performance.\n"
        "Mentored junior developers, fostering a culture of continuous learning and growth.\nImplemented best "
        "practices for code quality, testing, and documentation across the team."
    ),
    "ai_email": (
        "I hope this email finds you well. I wanted to reach out regarding the upcoming project timeline. After "
        "reviewing the current progress, it appears that we may need to adjust a few key milestones. I would "
        "appreciate the opportunity to discuss this with you at your earliest convenience. Please let me know a time "
        "that works best for you. Thank you for your time and consideration."
    ),
    "ai_blog_emdash": (
        "Remote work isn't just a trend — it's a fundamental shift in how we think about productivity. For many "
        "professionals, the flexibility to work from anywhere has transformed their daily routines. But with this "
        "freedom comes a unique set of challenges. Maintaining focus, building connections with colleagues, and "
        "setting clear boundaries all require intentional effort. The key is finding a balance that works for you — "
        "one that supports both your career goals and your well-being."
    ),
    "ai_student_essay": (
        "Climate change is one of the most significant challenges facing humanity today. Rising global temperatures "
        "have led to more frequent and severe weather events, including hurricanes, droughts, and floods. These "
        "changes have a profound impact on ecosystems, agriculture, and human health. To address this issue, "
        "governments, businesses, and individuals must work together to reduce greenhouse gas emissions. By investing "
        "in renewable energy and adopting sustainable practices, we can create a better future for generations to "
        "come."
    ),
    "ai_product": (
        "Our app is designed to help you stay organized and achieve your goals. With an intuitive interface and "
        "powerful features, managing your tasks has never been easier. Whether you're a busy professional or a "
        "student, our app adapts to your unique needs. Track your progress, set reminders, and collaborate with your "
        "team in real time. Experience the difference that smart organization can make in your daily life."
    ),
    "ai_cliche_essay": (
        "In today's fast-paced world, artificial intelligence plays a crucial role in modern software engineering. "
        "Furthermore, organizations must delve into comprehensive strategies to leverage nuanced automation "
        "effectively. Moreover, this multifaceted transformation is a testament to technological progress that "
        "underscores continuous innovation. In conclusion, adopting these seamless workflows is paramount for "
        "long-term success."
    ),
}

HUMAN_SAMPLES = {
    "human_casual_story": (
        "So I finally fixed the bike. Took three hours, two trips to the hardware store and one very creative swear "
        "word. The chain kept slipping because, it turns out, I'd put the rear wheel on crooked back in March. March! "
        "I've been riding a wonky bike for nine months and blaming the hills."
    ),
    "human_resume_terse": (
        "Software Engineer, Brightline Payments (2021-2024). Built the refunds service in Python/FastAPI; cut "
        "average refund time from 3 days to 4 hours. Moved 40 cron jobs to Airflow. On-call lead for 6 months, "
        "wrote the incident runbook we still use. Before that: 2 years at a 5-person agency doing Django sites for "
        "local shops. Skills: Python, Postgres, React, Docker, AWS (ECS, RDS)."
    ),
    "human_review": (
        "Bought these for my dad, who's 78 and hates anything with too many buttons. He figured them out in about "
        "ten minutes. Sound is fine, not amazing. The case is bulky, which annoyed him at first, but he keeps it in "
        "his coat pocket now. Battery lasts him most of a week. Would I pay full price? Probably not. On sale, sure."
    ),
    "human_news": (
        "The council voted 7-2 on Tuesday night to close the Elm Street library branch, ending a fight that has "
        "dragged on since spring. Residents packed the meeting; some held signs, one man brought his grandson's "
        "library card from 1994. Councillor Ruth Okafor, who voted against, said the decision was made \"before "
        "anyone walked in the door.\" The branch will shut on 31 January."
    ),
    "human_forum_tech": (
        "Had the same issue on Ubuntu 22.04. Turned out nginx was still holding port 80 from an old site I'd "
        "forgotten about, so certbot couldn't bind. `sudo ss -ltnp | grep :80` showed it straight away. Killed it, "
        "reran certbot, done. Might not be your problem, but worth a look before you start reinstalling things."
    ),
    "human_academic": (
        "We collected 214 survey responses between March and May 2023, of which 187 were complete. Response rates "
        "differed sharply by department (from 12% in Engineering to 61% in Nursing), so we weighted results by "
        "faculty size. Two items on the original scale loaded poorly (below 0.3) and were dropped. Table 2 reports "
        "the remaining eleven items. We note that self-report data of this kind tends to overstate weekly study hours."
    ),
    "human_opinion": (
        "I don't buy the argument that four-day weeks only work for tech companies. My sister runs a bakery. She "
        "tried it last year, mostly out of desperation because she couldn't keep staff. Did sales drop? A bit, on "
        "Mondays. Did she stop losing a baker every three months? Yes. That trade looks pretty good to me, and she's "
        "not exactly Google."
    ),
    "human_email": (
        "Hi Sam, quick one - can we push Thursday's call to Friday? The supplier still hasn't sent the revised "
        "quote and I'd rather not talk numbers until we have it. Friday after 2 works for me. If that's a pain, "
        "Monday morning is fine too. Cheers, Jo"
    ),
}

# Real, published human writing (public domain). Formal, no chatty markers: the hardest case
# for false positives.
HUMAN_FORMAL_SAMPLES = {
    "orwell_politics_language": (
        "Most people who bother with the matter at all would admit that the English language is in a bad way, but "
        "it is generally assumed that we cannot by conscious action do anything about it. Our civilization is "
        "decadent and our language — so the argument runs — must inevitably share in the general collapse. It "
        "follows that any struggle against the abuse of language is a sentimental archaism, like preferring candles "
        "to electric light or hansom cabs to aeroplanes."
    ),
    "darwin_origin_intro": (
        "When on board H.M.S. Beagle, as naturalist, I was much struck with certain facts in the distribution of "
        "the inhabitants of South America, and in the geological relations of the present to the past inhabitants "
        "of that continent. These facts seemed to me to throw some light on the origin of species, that mystery of "
        "mysteries, as it has been called by one of our greatest philosophers."
    ),
    "lincoln_gettysburg": (
        "Now we are engaged in a great civil war, testing whether that nation, or any nation so conceived and so "
        "dedicated, can long endure. We are met on a great battle-field of that war. We have come to dedicate a "
        "portion of that field, as a final resting place for those who here gave their lives that that nation might "
        "live. It is altogether fitting and proper that we should do this."
    ),
    "austen_pride_opening": (
        "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want "
        "of a wife. However little known the feelings or views of such a man may be on his first entering a "
        "neighbourhood, this truth is so well fixed in the minds of the surrounding families, that he is considered "
        "the rightful property of some one or other of their daughters."
    ),
}

# Added in a second round (cover letters, social posts, explainers, classic literature).
AI_SAMPLES.update({
 "ai_cover_letter": "I am writing to express my strong interest in the Marketing Coordinator position at your company. With a background in digital marketing and a passion for creating engaging content, I am confident in my ability to contribute to your team. In my previous role, I successfully managed social media campaigns that increased engagement and brand awareness. I am excited about the opportunity to bring my skills and enthusiasm to your organization.",
 "ai_history_answer": "The Industrial Revolution was a period of major economic and social change that began in Britain in the late eighteenth century. It marked a shift from agricultural economies to industrial ones, driven by new technologies such as the steam engine. Factories emerged as centers of production, drawing workers from rural areas into growing cities. While it brought economic growth and innovation, it also led to difficult working conditions and environmental challenges.",
 "ai_health_tips": "Getting enough sleep is essential for both physical and mental health. Most adults need between seven and nine hours each night to function at their best. A consistent sleep schedule can help regulate your body's internal clock. Limiting screen time before bed and creating a relaxing bedtime routine can also improve sleep quality. If sleep problems persist, it may be helpful to consult a healthcare professional.",
 "ai_linkedin": "Excited to share that I've started a new chapter in my career! After an incredible journey at my previous company, I'm thrilled to join an amazing team that shares my passion for innovation. I'm grateful for the mentors and colleagues who have supported me along the way. Looking forward to the challenges and opportunities ahead!",
 "ai_book_summary": "The novel follows a young woman who returns to her hometown after many years away. As she reconnects with old friends and family, she is forced to confront painful memories from her past. Through her journey, the story explores themes of forgiveness, identity, and the meaning of home. The author's vivid descriptions and complex characters create a moving and thought-provoking read.",
 "ai_tech_explainer": "Cloud computing allows businesses to access computing resources over the internet instead of maintaining their own servers. This model offers greater flexibility, as companies can scale their resources up or down based on demand. It also reduces upfront costs, since organizations only pay for what they use. However, it is important to consider factors such as security, compliance, and vendor reliability when choosing a cloud provider.",
})

HUMAN_FORMAL_SAMPLES.update({
 "dickens_two_cities": "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness, it was the epoch of belief, it was the epoch of incredulity, it was the season of Light, it was the season of Darkness, it was the spring of hope, it was the winter of despair.",
 "thoreau_walden": "I went to the woods because I wished to live deliberately, to front only the essential facts of life, and see if I could not learn what it had to teach, and not, when I came to die, discover that I had not lived. I did not wish to live what was not life, living is so dear; nor did I wish to practise resignation, unless it was quite necessary.",
 "twain_huck": "You don't know about me without you have read a book by the name of The Adventures of Tom Sawyer; but that ain't no matter. That book was made by Mr. Mark Twain, and he told the truth, mainly. There was things which he stretched, but mainly he told the truth.",
 "human_recipe_note": "Don't skip the salt in the water, seriously. I used to and the pasta always tasted flat. Big pot, lots of water, salt it till it tastes like a mild soup. Pull the pasta a minute before the packet says, it finishes in the sauce. Save a mug of the water before you drain it.",
 "human_cover_letter": "I'm applying for the warehouse supervisor job you posted last week. I've worked at Dunmore Logistics since 2019, first on nights and for the last two years running the day shift of about 15 people. We moved to a new scanning system last spring and I trained most of the team on it. I'm looking for somewhere closer to home - the commute is 70 minutes each way.",
 "human_wiki_style": "The town lies on the east bank of the river, about 12 km north of the county seat. It received a market charter in 1287 and grew around the wool trade until the 1600s, when the river silted up. The parish church, rebuilt in 1860, keeps a Norman doorway from the earlier building. The population at the 2021 census was 4,312.",
})
