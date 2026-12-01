---
title: 'Who Gets Named Together: A Graph of Secretary of State Speeches'
permalink: /posts/sos-graph/
tags:
  - secretary of state
  - graphs
  - datasets
---
{% include base_path %}

<!-- Draft intro: replace with your own framing of the dataset and the graph. -->
The U.S. Secretary of State Speech Dataset covers more than 17,000 public remarks, from Madeleine Albright in 1997 to Marco Rubio today. Below, each remark is turned into links between the people and countries it names. Two names are linked when they appear in the same remark, and the strongest links form the network.

<iframe src="{{ base_path }}/assets/sos-graph/" title="Interactive co-mention graph of Secretary of State remarks" loading="lazy" style="width:100%;height:640px;border:1px solid #ddd;border-radius:6px"></iframe>

<p style="font-size:0.85em"><a href="{{ base_path }}/assets/sos-graph/" target="_blank" rel="noopener">Open the graph full screen</a></p>

**How to read it**

- Scroll or pinch to zoom, and drag to pan. Hover over or tap a node to see its details and highlight its neighbors.
- Use the dropdown to switch between all Secretaries and a single Secretary's tenure.
- Node size reflects how many links a node has. Orange nodes are Secretaries of State, green nodes are people, and blue nodes are countries.
- The **Table** button lists every node shown, with how many remarks name it.

To open the graph at a particular era, add it to the address, e.g. `/assets/sos-graph/#kerry`.
