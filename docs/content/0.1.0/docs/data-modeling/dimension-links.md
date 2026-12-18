---
weight: 6
title: "Dimension Links"
mermaid: true
---

## Dimension Links

Dimension links help build out DJ's dimensional metadata graph, a key component of the DJ DAG.
There are two types of dimension links: [join links](#join-links) and [alias/reference links](#reference-link).

### Join Links

You can configure a join link between a dimension node and any source, transform, or dimension nodes. Configuring this
join link will make it so that all dimension attributes on the dimension node are accessible by the original node. 

Let's look at an example to understand what "accessible" means in this context.

Here is a simple dimension join link configured between the `events` source node and the `user` dimension node:
<!--

  background-color: #ffefd0 !important;
  color: #a96621;
  background-color: #cf7d2950 !important;
  color: #cf7d29;

  background-color: #7eb46150 !important;
  color: #7eb461;

-->

{{< mermaid class="bg-light text-center" >}}
erDiagram
    %%{init: {"theme": "default", "themeCSS": [
        "[id*=events] .er.entityBox { fill: #7eb46150; stroke: #7eb46150; } [id*=events] .er.attributeBoxEven { fill: #fff; stroke: #7eb46150; } [id*=events] .er.attributeBoxOdd { fill: #fff; stroke: #7eb46150; }",
        "[id*=user] .er.entityBox { fill: #ffefd0; stroke: #a9662150; } [id*=user] .er.attributeBoxEven { fill: #fff; stroke: #a9662150; } [id*=user] .er.attributeBoxOdd { fill: #fff; stroke: #a9662150; }"
    ]}}%%
    "events" {
        user_id long 
        country_id int
        event_secs long
        event_ts long
    }
   "user" {
        int id PK
        str username
        str name
        str registration_country
    }
   "events" ||--o{ "Dimension Join Link" : "linked via"
   "user" ||--o{ "Dimension Join Link" : "linked via"

   "Dimension Join Link" {
        str join_on "events.user_id = user.id"
        enum join_type "LEFT"
        str role "event_user"
    }
{{< /mermaid >}}

This join link was configured using `events`'s `user_id` column joined to the `user` dimension's `id` column. This
tells DJ how to perform a join, should we ever need the `country` dimension for any of the `events` node's 
downstream metrics.

{{< alert icon="👉" >}}
In most cases, the join link's `join_on` clause will just be equality comparisons between the primary key and foreign 
key columns of the original node and the dimension node. However, more complex join clauses can be configured if 
desired, including the ability to specify `RIGHT`, `LEFT` or `INNER` join links.
{{< /alert >}}

Let's also assume that this metric `total_event_duration` was created using the `events` source node:

{{< mermaid class="bg-light text-center" >}}
erDiagram
    %%{init: {"theme": "default", "themeCSS": [
        "[id*=TotalEventDuration] .er.entityBox { fill: #fad7dd; stroke: #a27e8650; } [id*=TotalEventDuration] .er.attributeBoxEven { fill: #fff; stroke: #a27e8650; } [id*=TotalEventDuration] .er.attributeBoxOdd { fill: #fff; stroke: #a27e8650; } ",
        "[id*=events] .er.entityBox { fill: #7eb46150; stroke: #7eb46150; } [id*=events] .er.attributeBoxEven { fill: #fff; stroke: #7eb46150; } [id*=events] .er.attributeBoxOdd { fill: #fff; stroke: #7eb46150; } "
    ]}}%%
    "events" {
        user_id long 
        country_id int
        event_secs long
        event_ts long
    }
   "TotalEventDuration"["total_event_duration"] {
        query sum[event_secs]
    }
   "events" ||--o| "TotalEventDuration" : "queries from"
{{< /mermaid >}}

After the dimension link, all dimension attributes on the `user` dimension node (`id`, `username`, `name` etc) 
will be available to the `total_event_duration` metric to optionally group or filter by.  When someone asks DJ for
the `total_event_duration` metric grouped by the `user`'s `registration_country`, DJ will use the configured join link
to build a join between the `user` dimension and the `events` source node.

#### Configuring Join Links

Dimension join links can be configured in DJ using the following:

{{< tabs "connecting dimension" >}}
{{< tab "curl" >}}
```sh
curl -X 'POST' \
  'http://localhost:8000/nodes/default.events/columns/user_id/?dimension=default.user&dimension_column=id' \
  -H 'accept: application/json'
```
{{< /tab >}}
{{< tab "python" >}}

```py
dimension = dj.dimension("default.events")
dimension.link_dimension(
    column="user_id",
    dimension="default.user",
    dimension_column="id",
)
```
{{< /tab >}}
{{< tab "javascript" >}}
```js
dj.dimensions.link("default.events", "user_id", "default.user", "id").then(data => console.log(data))
```
{{< /tab >}}
{{< /tabs >}}

#### Additional Links

Some dimensions themselves may include join links to other dimensions, adding to the available join paths and 
allowing DJ to discover more dimensions that can be used by downstream metrics. Let's walk through an example of such
a case.

Extending from the example above, let's add on a `country` dimension node:

{{< mermaid class="bg-light text-center" >}}
%%{init: {"theme": "default", "themeCSS": [
    "[id*=events] .er.entityBox { fill: #7eb46150; stroke: #7eb46150; } [id*=events] .er.attributeBoxEven { fill: #fff; stroke: #7eb46150; } [id*=events] .er.attributeBoxOdd { fill: #fff; stroke: #7eb46150; }",
    "[id*=user] .er.entityBox { fill: #ffefd0; stroke: #a9662150; } [id*=user] .er.attributeBoxEven { fill: #fff; stroke: #a9662150; } [id*=user] .er.attributeBoxOdd { fill: #fff; stroke: #a9662150; }",
    "[id*=country] .er.entityBox { fill: #ffefd0; stroke: #a9662150; } [id*=country] .er.attributeBoxEven { fill: #fff; stroke: #a9662150; } [id*=country] .er.attributeBoxOdd { fill: #fff; stroke: #a9662150; }"
]}}%%
erDiagram
    "events" {
        user_id long 
        country_id int
        event_secs long
        event_ts long
    }
   "user" {
        int id PK
        str username
        str name
        str registration_country
    }
   "country" {
        int id PK
        str name
        long population
    }
   "events" ||--o{ "Dimension Join Link" : "linked via"
   "user" ||--o{ "Dimension Join Link" : "linked via"

   "Dimension Join Link" {
        str join_on "events.user_id = user.id"
        enum join_type "LEFT"
        str role "event_user"
    }
{{< /mermaid >}}

This can be linked to the `user` dimension node using the node's `registration_country` column:

{{< mermaid class="bg-light text-center" >}}
%%{init: {"theme": "default", "themeCSS": [
    "[id*=events] .er.entityBox { fill: #7eb46150; stroke: #7eb46150; } [id*=events] .er.attributeBoxEven { fill: #fff; stroke: #7eb46150; } [id*=events] .er.attributeBoxOdd { fill: #fff; stroke: #7eb46150; }",
    "[id*=user] .er.entityBox { fill: #ffefd0; stroke: #a9662150; } [id*=user] .er.attributeBoxEven { fill: #fff; stroke: #a9662150; } [id*=user] .er.attributeBoxOdd { fill: #fff; stroke: #a9662150; }",
    "[id*=country] .er.entityBox { fill: #ffefd0; stroke: #a9662150; } [id*=country] .er.attributeBoxEven { fill: #fff; stroke: #a9662150; } [id*=country] .er.attributeBoxOdd { fill: #fff; stroke: #a9662150; }"
]}}%%
erDiagram
    "events" {
        user_id long 
        country_id int
        event_secs long
        event_ts long
    }
   "user" {
        int id PK
        str username
        str name
        str registration_country
    }
   "country" {
        int id PK
        str name
        long population
    }
   "events" ||--o{ "Dimension Join Link" : "linked via"
   "user" ||--o{ "Dimension Join Link" : "linked via"

   "user" ||--o{ "Dimension Join Link 2" : "linked via"
   "country" ||--o{ "Dimension Join Link 2" : "linked via"

   "Dimension Join Link" {
        str join_on "events.user_id = user.id"
        enum join_type "LEFT"
        str role "event_user"
    }

   "Dimension Join Link 2" {
        str join_on "user.registration_country = country.id"
        enum join_type "LEFT"
        str role "registration_country"
    }
{{< /mermaid >}}

Now `events` and its downstream metric `total_event_duration` will have additional dimensions available:
`country.id`, `country.name`, `country.population`, in additional to the dimensions from the `user` dimension
node.

#### Dimension Roles

{{< alert icon="👉" >}}
Note the `role` attribute on the dimension link from above.
{{< /alert >}}

The dimension link's `role` attribute is used to distinguish between dimensions that play different roles 
for a given node. In this case, the `country` dimension represents a user's `registration_country`, but it can
also play a different role, like representing the country an event was recorded in.

Let's look at an example:

{{< mermaid class="bg-light text-center" >}}
%%{init: {"theme": "default", "themeCSS": [
    "[id*=events] .er.entityBox { fill: #7eb46150; stroke: #7eb46150; } [id*=events] .er.attributeBoxEven { fill: #fff; stroke: #7eb46150; } [id*=events] .er.attributeBoxOdd { fill: #fff; stroke: #7eb46150; }",
    "[id*=user] .er.entityBox { fill: #ffefd0; stroke: #a9662150; } [id*=user] .er.attributeBoxEven { fill: #fff; stroke: #a9662150; } [id*=user] .er.attributeBoxOdd { fill: #fff; stroke: #a9662150; }",
    "[id*=country] .er.entityBox { fill: #ffefd0; stroke: #a9662150; } [id*=country] .er.attributeBoxEven { fill: #fff; stroke: #a9662150; } [id*=country] .er.attributeBoxOdd { fill: #fff; stroke: #a9662150; }"
]}}%%
erDiagram
    "events" {
        user_id long 
        country_id int
        event_secs long
        event_ts long
    }
   "user" {
        int id PK
        str username
        str name
        str registration_country
    }
   "country" {
        int id PK
        str name
        long population
    }

   "user" ||--o{ "Dimension Join Link 2" : "linked via"
   "country" ||--o{ "Dimension Join Link 2" : "linked via"

   "events" ||--o{ "👉Dimension Join Link 3" : "linked via"
   "country" ||--o{ "👉Dimension Join Link 3" : "linked via"

   "events" ||--o{ "Dimension Join Link" : "linked via"
   "user" ||--o{ "Dimension Join Link" : "linked via"

   "Dimension Join Link" {
        str join_on "events.user_id = user.id"
        enum join_type "LEFT"
        str role "event_user"
    }

   "Dimension Join Link 2" {
        str join_on "user.registration_country = country.id"
        enum join_type "LEFT"
        str role "registration_country"
    }

   "👉Dimension Join Link 3" {
        str join_on "events.country_id = country.id"
        enum join_type "LEFT"
        str role "👉event_country"
    }
{{< /mermaid >}}

In this case, the `country` dimension was linked to both `user` (as the role `registration_country`) and to `events` (as
the role `event_country`). After this link is in place, request the `country.name` dimension for the `events` node will 
be ambiguous without choosing a role. 

DJ will distinguish between the two dimension roles with the following syntax:
* `country.name[registration_country]`
* `country.name[event_country]`

Or more generally, `<dimension>[<role>]`. The `[role]` part can be safely omitted if there is only a single role
defined for that dimension.

#### Default Values for Unmatched Rows

With a `LEFT` or `RIGHT` join, a row with no match in the dimension gets NULL for every dimension column. You can set
`default_values` on the link to choose what those rows show instead. It is a map from a column type to the literal
to use for columns of that type:

{{< tabs "default values" >}}
{{< tab "yaml" >}}
```yaml
dimension_links:
  - type: join
    dimension_node: default.plans
    join_type: left
    join_on: default.events.plan_id = default.plans.plan_id
    default_values:
      string: Unknown
      integer: -1
      date: "1970-01-01"
```
{{< /tab >}}
{{< tab "curl" >}}
```sh
curl -X 'POST' \
  'http://localhost:8000/nodes/default.events/link' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
    "dimension_node": "default.plans",
    "join_type": "left",
    "join_on": "default.events.plan_id = default.plans.plan_id",
    "default_values": {"string": "Unknown", "integer": -1, "date": "1970-01-01"}
  }'
```
{{< /tab >}}
{{< /tabs >}}

The supported types are `string`, `integer`, `decimal`, `boolean`, `date`, and `timestamp`. DJ checks each value when
you save the link, so `integer: abc`, `date: tomorrow`, or a type name outside this list is rejected.

Each dimension column uses the entry that matches its own type:

| Type | Column types it covers | Example entry | Rendered as |
| ---- | ---- | ---- | ---- |
| `string` | `string`, `varchar`, `char`, `text` | `Unknown` | `'Unknown'` |
| `integer` | `tinyint`, `smallint`, `int`, `integer`, `bigint`, `long` | `-1` | `-1` |
| `decimal` | `float`, `double`, `real`, `decimal(p,s)`, `numeric`, `number` | `0.5` | `0.5` |
| `boolean` | `boolean` | `false` | `False` |
| `date` | `date` | `"1970-01-01"` | `DATE '1970-01-01'` |
| `timestamp` | `timestamp`, with or without a time zone | `"1970-01-01T00:00:00"` | `TIMESTAMP '1970-01-01 00:00:00'` |

A `decimal(10,2)` column and a `double` column both take the `decimal` entry. A column with no matching entry, or a
type that has no category such as `binary`, stays NULL for unmatched rows. Updating a link replaces its whole
`default_values` map, so list every type you want to keep.

##### Generated SQL

The examples below link `default.events` to a `default.plans` dimension with
`default_values: {string: Unknown, integer: -1}`, where `plan_name` is a string and `tier` is an integer. The SQL is
shortened to the relevant lines.

Requesting attributes wraps each one in `COALESCE` with the default for its type:

```sql
SELECT COALESCE(t2.plan_name, 'Unknown') AS plan_name,
       COALESCE(t2.tier, -1) AS tier
FROM default_events t1
LEFT OUTER JOIN default_plans t2 ON t1.plan_id = t2.plan_id
```

Requesting only the dimension's key, such as `default.plans.plan_id`, lets DJ skip the join and read the key from the
events table's own foreign key. Events with no matching plan still show the default:

```sql
SELECT COALESCE(t1.plan_id, -1) AS plan_id,
       SUM(t1.elapsed_secs) AS elapsed_secs_sum
FROM default_events t1
GROUP BY COALESCE(t1.plan_id, -1)
```

A filter on a defaulted column compares the value the query shows. Filtering on `default.plans.plan_name = 'Unknown'`
therefore keeps the unmatched events, and DJ applies the filter after the join instead of inside the dimension's own
query, where it would remove the rows that the default fills in:

```sql
SELECT COALESCE(t2.plan_name, 'Unknown') AS plan_name, ...
FROM default_events t1
LEFT OUTER JOIN default_plans t2 ON t1.plan_id = t2.plan_id
WHERE COALESCE(t2.plan_name, 'Unknown') = 'Unknown'
```

Grouping by a defaulted column uses the same expression as the SELECT, so unmatched events and events whose plan is
really named `Unknown` land in one group:

```sql
SELECT COALESCE(t2.plan_name, 'Unknown') AS plan_name,
       SUM(t1.elapsed_secs) AS elapsed_secs_sum
FROM default_events t1
LEFT OUTER JOIN default_plans t2 ON t1.plan_id = t2.plan_id
GROUP BY COALESCE(t2.plan_name, 'Unknown')
```

##### Defaults and COALESCE in the Dimension Node

If a dimension node's own query uses `COALESCE`, for example `COALESCE(plan_name, 'Unknown') AS plan_name`, that only
fills NULLs inside rows the dimension has. An event whose plan is missing from the dimension never reaches that
expression, and its `plan_name` is NULL after the join. A link default is applied after the join, so it covers those
unmatched rows as well as NULLs that were already in matched rows. Use `COALESCE` in the dimension when you want a
fallback for every consumer of the dimension, and `default_values` when unmatched rows should show a value for this
particular link.

##### The Single `default_value`

Older links may set one `default_value`, a single string, number, or boolean. It applies to every column of the
dimension, so it is wrapped around all projected columns, rendered to suit each column's type where it can be (a
numeric column gets a bare number, and a value that doesn't fit the column's type is quoted as a string). It is still
accepted, but a single value rarely suits columns of different types, for example `'Unknown'` on an integer column.
Deploying a link with `default_value` produces a warning. Prefer `default_values`, and use
`default_values: {string: <value>}` to get the string-only behavior that `default_value` was usually meant for. A link
cannot set both fields, and setting one on an existing link clears the other.

{{< alert icon="👉" >}}
Defaults only matter for `LEFT` and `RIGHT` join types, as these are the join types that can produce NULL values from
unmatched rows.
{{< /alert >}}

#### Spark Join Strategy Hints

When running DJ-generated SQL on Apache Spark, you can optionally declare a join strategy hint on a dimension link
using the `spark_hints` field. This tells Spark which join algorithm to use for that particular dimension join,
without changing any query code.

Supported strategies:

| Value | Spark hint emitted | When to use |
| ---- | ---- | ---- |
| `broadcast` | `BROADCAST` | Dimension table is small enough to broadcast to all executors |
| `merge` | `MERGE` | Both sides are large and have a sort order you want to preserve |
| `shuffle_hash` | `SHUFFLE_HASH` | One side is significantly smaller after shuffling |
| `shuffle_replicate_nl` | `SHUFFLE_REPLICATE_NL` | Cartesian-style joins where no join key is available |

When set, DJ emits the hint immediately after `SELECT` using Spark's optimizer hint syntax.
For a single broadcast hint on the `user` dimension link, the generated SQL looks like:

```text
SELECT /*+ BROADCAST(t2) */
    t1.event_secs,
    t2.name AS user_name
FROM events t1
LEFT JOIN user t2 ON t1.user_id = t2.id
```

Multiple hints are combined into a single hint block when several dimension links carry `spark_hints`:

```text
SELECT /*+ BROADCAST(t2), MERGE(t3) */
    t2.name AS user_name,
    t3.name AS country_name
FROM events t1
LEFT JOIN user t2 ON t1.user_id = t2.id
LEFT JOIN country t3 ON t1.country_id = t3.id
```

{{< alert icon="👉" >}}
`spark_hints` is purely advisory — it is passed through to Spark as a planner hint and has no effect on
non-Spark query engines. Omit it (or leave it `null`) when targeting Trino, DuckDB, or other engines.
{{< /alert >}}

### Reference Link

You can configure a dimension alias/reference between a particular column on a table/view-like node
(source, transform, dimension) and a column on a dimension node. An example of the alias/reference link:
{{< mermaid class="bg-light text-center" >}}
%%{init: {"theme": "default", "themeCSS": [
    "[id*=events] .er.entityBox { fill: #7eb46150; stroke: #7eb46150; } [id*=events] .er.attributeBoxEven { fill: #fff; stroke: #7eb46150; } [id*=events] .er.attributeBoxOdd { fill: #fff; stroke: #7eb46150; }",
    "[id*=country] .er.entityBox { fill: #ffefd0; stroke: #a9662150; } [id*=country] .er.attributeBoxEven { fill: #fff; stroke: #a9662150; } [id*=country] .er.attributeBoxOdd { fill: #fff; stroke: #a9662150; }"
]}}%%
erDiagram
    "events" {
        long user_id 
        string country_name
        long event_secs
        long event_ts
    }
   "country" {
        int id PK
        str name
        long population
    }
   "events" ||--o{ "Dimension Alias": ""
   "country" ||--o{ "Dimension Alias" : ""

   "Dimension Alias" {
        str column "events.country_name"
        str dimension_column "country.name"
        str role "event_country"
    }
{{< /mermaid >}}

In this case, configuring a reference between `events.country_name` and `country.name` will indicate that the 
semantic meaning behind the `events.country_name` column refers to the `default.country` dimension's `name` field.

If someone requests `events` with the dimension `default.country.name` (or the metric `total_event_duration` with the 
same dimension), DJ will know **not** to perform a join to the country dimension, since the `name` attribute is 
already available directly on the original node.
