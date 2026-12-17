"""
Tests for the ``defaultBranchOnly`` filter of ``findNodes`` and ``findNodesPaginated``.

Every git-backed namespace branch holds a full copy of its repo's nodes; the filter
keeps the nodes on the repo's default branch. What counts as the default branch is
whatever ``gitInfo.isDefaultBranch`` reports, so each case here is also checked
against that field. The SQL planner and the ORM path must return identical results.
"""

from unittest import mock

import pytest
import pytest_asyncio
import sqlalchemy as sa
from httpx import AsyncClient
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncSession

from datajunction_server.api.graphql.sql_planner import plan_page
from datajunction_server.database.namespace import (
    NodeNamespace,
    non_default_branch_namespaces,
)
from datajunction_server.database.node import Node, NodeRevision
from datajunction_server.database.tag import Tag, TagNodeRelationship
from datajunction_server.database.user import User
from datajunction_server.models.node_type import NodeType

from .sql_planner_test import graphql, planned_and_orm

REPO = "org/repo"


def namespace(name: str, **config) -> dict:
    return {"namespace": name, **config}


# Namespace rows, in creation order (a parent comes before its branches).
NAMESPACES = [
    # A git root: no branch of its own, names the default branch.
    namespace("root", github_repo_path=REPO, default_branch="main"),
    namespace("root.main", git_branch="main", parent_namespace="root"),
    namespace("root.feat", git_branch="feat", parent_namespace="root"),
    # Not a branch, and only sharing a string prefix with ``root.feat``.
    namespace("root.feat_x"),
    # A default branch nested under a non-default one, and the reverse.
    namespace("root.feat.back_on_main", git_branch="main", parent_namespace="root"),
    namespace("root.main.nested_feat", git_branch="feat", parent_namespace="root"),
    # Below a branch, with git config of its own that makes the branch the default.
    namespace("root.feat.odd", github_repo_path=REPO, default_branch="feat"),
    # An empty branch name is no branch.
    namespace("root.blank", git_branch=""),
    # A self-contained repo whose root is the default branch.
    namespace(
        "solo",
        github_repo_path=REPO,
        git_branch="main",
        default_branch="main",
    ),
    namespace("solo.sub"),
    # A repo with no default branch: nothing on it is known to be the default.
    namespace("nodefault", github_repo_path=REPO),
    namespace("nodefault.main", git_branch="main", parent_namespace="nodefault"),
    # Branches linked to a root outside their own namespace hierarchy.
    namespace("linked", github_repo_path=REPO, default_branch="main"),
    namespace("linked_main", git_branch="main", parent_namespace="linked"),
    namespace("linked_feat", git_branch="feat", parent_namespace="linked"),
    # A branch with no repository anywhere: no git info at all.
    namespace("norepo", git_branch="feat"),
    namespace("plain"),
    namespace("plain.sub"),
]

# Node namespaces, and whether their nodes are on the default branch.
# ``root.feat.deeper`` and ``root.feat.odd.deeper`` have no namespace row.
EXPECTED = {
    "root": True,
    "root.main": True,
    "root.main.sub": True,
    "root.feat": False,
    "root.feat.sub": False,
    "root.feat.deeper.still": False,
    "root.feat_x": True,
    "root.feat.back_on_main": True,
    "root.feat.back_on_main.sub": True,
    "root.main.nested_feat": False,
    "root.feat.odd": True,
    "root.feat.odd.deeper": True,
    "root.blank": True,
    "solo": True,
    "solo.sub": True,
    "nodefault": True,
    "nodefault.main": False,
    "linked": True,
    "linked_main": True,
    "linked_feat": False,
    "norepo": True,
    "plain": True,
    "plain.sub": True,
}


@pytest_asyncio.fixture
async def branches(
    client_with_roads: AsyncClient,
    session: AsyncSession,
    current_user: User,
) -> AsyncClient:
    """A metric (tagged) and a source in every namespace above, beside the roads nodes."""
    session.add_all(NodeNamespace(**spec) for spec in NAMESPACES)
    await session.commit()
    tag = Tag(name="report", tag_type="report", created_by_id=current_user.id)
    session.add(tag)
    await session.flush()
    for ns in EXPECTED:
        for kind, node_type in (("m", NodeType.METRIC), ("s", NodeType.SOURCE)):
            name = f"{ns}.{kind}"
            node = Node(
                name=name,
                type=node_type,
                current_version="v1",
                namespace=ns,
                created_by_id=current_user.id,
            )
            session.add(
                NodeRevision(
                    node=node,
                    name=name,
                    display_name=name,
                    type=node_type,
                    version="v1",
                    created_by_id=current_user.id,
                ),
            )
            await session.flush()
            if kind == "m":
                session.add(TagNodeRelationship(tag_id=tag.id, node_id=node.id))
    await session.commit()
    session.expunge_all()
    return client_with_roads


def names_in(*, on_default: bool) -> set[str]:
    return {
        f"{ns}.{kind}"
        for ns, default in EXPECTED.items()
        if default == on_default
        for kind in ("m", "s")
    }


KEPT, DROPPED = names_in(on_default=True), names_in(on_default=False)
ALL = KEPT | DROPPED

LIST = """
query Q($filter: Boolean, $types: [NodeType!], $tags: [String!], $ns: String) {
  findNodes(
    limit: 1000, defaultBranchOnly: $filter, nodeTypes: $types, tags: $tags,
    namespace: $ns
  ) {
    name
    gitInfo { isDefaultBranch }
  }
}
"""

PAGE = """
query Q($filter: Boolean, $types: [NodeType!], $tags: [String!], $ns: String,
        $after: String, $limit: Int) {
  findNodesPaginated(
    limit: $limit, after: $after, defaultBranchOnly: $filter, nodeTypes: $types,
    tags: $tags, namespace: $ns
  ) {
    pageInfo { hasNextPage endCursor }
    edges { node { name gitInfo { isDefaultBranch } } }
  }
}
"""


def listed(response: dict) -> list[dict]:
    return response["data"]["findNodes"]


def paged(response: dict) -> list[dict]:
    return [e["node"] for e in response["data"]["findNodesPaginated"]["edges"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("query,rows", [(LIST, listed), (PAGE, paged)])
async def test_default_branch_only_keeps_default_branch_nodes(
    branches: AsyncClient,
    query: str,
    rows,
) -> None:
    """Both paths drop exactly the non-default branch copies and keep the rest."""
    variables = {"filter": True, "limit": 1000}
    orm, planned, served = await planned_and_orm(branches, query, variables)
    assert served
    assert planned == orm

    everything = rows(await graphql(branches, query, {"limit": 1000}))
    got = {n["name"] for n in rows(planned)}
    assert got == {n["name"] for n in everything} - DROPPED
    assert KEPT <= got
    assert not got & DROPPED
    # Nodes outside any git namespace are kept.
    assert "default.repair_orders" in got
    assert len(rows(planned)) == len(got)

    # The filter and ``gitInfo.isDefaultBranch`` agree, node for node.
    for node in rows(planned):
        info = node["gitInfo"]
        assert info is None or info["isDefaultBranch"] is True
    by_name = {n["name"]: n for n in everything}
    for name in DROPPED:
        assert by_name[name]["gitInfo"]["isDefaultBranch"] is False
    for name in KEPT:
        info = by_name[name]["gitInfo"]
        assert info is None or info["isDefaultBranch"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("query,rows", [(LIST, listed), (PAGE, paged)])
@pytest.mark.parametrize("variables", [{}, {"filter": False}])
async def test_default_branch_only_off_changes_nothing(
    branches: AsyncClient,
    query: str,
    rows,
    variables: dict,
) -> None:
    """Unset and false return every node, copies on non-default branches included."""
    variables = {**variables, "limit": 1000}
    orm, planned, served = await planned_and_orm(branches, query, variables)
    assert served
    assert planned == orm
    got = {n["name"] for n in rows(planned)}
    assert DROPPED <= got
    assert KEPT <= got
    assert got == {
        n["name"] for n in rows(await graphql(branches, query, {"limit": 1000}))
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("query,rows", [(LIST, listed), (PAGE, paged)])
@pytest.mark.parametrize(
    "variables,expect",
    [
        ({"types": ["METRIC"]}, lambda n: n.endswith(".m")),
        ({"types": ["SOURCE"]}, lambda n: n.endswith(".s")),
        ({"tags": ["report"]}, lambda n: n.endswith(".m")),
        ({"tags": ["report"], "types": ["METRIC"]}, lambda n: n.endswith(".m")),
        ({"ns": "root"}, lambda n: n.startswith("root.")),
        ({"ns": "root.feat"}, lambda n: n.startswith("root.feat.")),
        ({"ns": "root.feat.odd"}, lambda n: n.startswith("root.feat.odd.")),
        ({"ns": "nope"}, lambda n: False),
    ],
)
async def test_default_branch_only_with_other_filters(
    branches: AsyncClient,
    query: str,
    rows,
    variables: dict,
    expect,
) -> None:
    """The filter combines with tags, node types and namespace."""
    variables = {**variables, "filter": True, "limit": 1000}
    orm, planned, served = await planned_and_orm(branches, query, variables)
    assert served
    assert planned == orm
    got = {n["name"] for n in rows(planned)}
    wanted = {n for n in KEPT if expect(n)}
    assert got & ALL == wanted
    if "ns" in variables:
        assert got <= ALL


@pytest.mark.asyncio
async def test_default_branch_only_in_an_unselected_namespace_is_empty(
    branches: AsyncClient,
) -> None:
    """A namespace that holds only non-default copies has nothing to return."""
    orm, planned, served = await planned_and_orm(
        branches,
        PAGE,
        {"filter": True, "ns": "root.main.nested_feat", "limit": 10},
    )
    assert served
    assert planned == orm == {
        "data": {
            "findNodesPaginated": {
                "pageInfo": {"hasNextPage": False, "endCursor": None},
                "edges": [],
            },
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("limit,ns", [(1, "root"), (7, None), (60, None)])
async def test_default_branch_only_cursor_pagination(
    branches: AsyncClient,
    limit: int,
    ns: str | None,
) -> None:
    """Paging with ``after`` visits every kept node once, on both paths."""
    seen: list[str] = []
    after = None
    for _ in range(100):
        variables = {"filter": True, "limit": limit, "after": after, "ns": ns}
        orm, planned, served = await planned_and_orm(branches, PAGE, variables)
        assert served
        assert planned == orm
        seen += [n["name"] for n in paged(planned)]
        info = planned["data"]["findNodesPaginated"]["pageInfo"]
        if not info["hasNextPage"]:
            break
        after = info["endCursor"]
    assert len(seen) == len(set(seen))
    assert not set(seen) & DROPPED
    everything = {
        n["name"]
        for n in paged(await graphql(branches, PAGE, {"limit": 1000, "ns": ns}))
    }
    assert set(seen) == everything - DROPPED
    assert (KEPT & everything) <= set(seen)


@pytest.mark.asyncio
async def test_default_branch_only_total_count(branches: AsyncClient) -> None:
    """``totalCount`` counts the same nodes the filter returns."""
    query = (
        "query Q($filter: Boolean) { findNodesPaginated(limit: 5, "
        "defaultBranchOnly: $filter) { totalCount edges { node { name } } } }"
    )
    total = {}
    for flag in (False, True):
        orm, planned, served = await planned_and_orm(branches, query, {"filter": flag})
        assert served
        assert planned == orm
        total[flag] = planned["data"]["findNodesPaginated"]["totalCount"]
    assert total[False] - total[True] == len(DROPPED)
    kept = {n["name"] for n in paged(await graphql(branches, PAGE, {"filter": True, "limit": 1000}))}
    assert total[True] == len(kept)


@pytest.mark.asyncio
async def test_default_branch_only_report_cube_query_shape(
    branches: AsyncClient,
) -> None:
    """The shape of a tag-filtered report search across all namespaces."""
    query = """
    query Q($tags: [String!]) {
      findNodesPaginated(
        tags: $tags, nodeTypes: [METRIC], limit: 1000, includeTeam: false,
        missingDescription: false, missingOwner: false, hasMaterialization: false,
        orphanedDimension: false, orderBy: CREATED_AT, ascending: false,
        defaultBranchOnly: true
      ) {
        edges {
          node {
            name
            tags { name }
            createdBy { username }
            owners { username }
            current { description displayName }
            gitInfo { repo branch defaultBranch isDefaultBranch parentNamespace }
          }
        }
      }
    }
    """
    orm, planned, served = await planned_and_orm(branches, query, {"tags": ["report"]})
    assert served
    assert planned == orm
    nodes = paged(planned)
    assert {n["name"] for n in nodes} == {n for n in KEPT if n.endswith(".m")}
    assert all(n["tags"] == [{"name": "report"}] for n in nodes)
    solo = next(n for n in nodes if n["name"] == "solo.m")
    assert solo["gitInfo"] == {
        "repo": REPO,
        "branch": "main",
        "defaultBranch": "main",
        "isDefaultBranch": True,
        "parentNamespace": None,
    }


@pytest.mark.asyncio
async def test_non_default_branch_namespaces_matches_git_info(
    branches: AsyncClient,
    session: AsyncSession,
) -> None:
    """The SQL set is the node namespaces whose git info says ``is_default_branch`` false."""
    from datajunction_server.internal.namespaces import resolve_git_info_from_map

    rows = (await session.execute(sa.select(NodeNamespace))).scalars().all()
    ns_map = {row.namespace: row for row in rows}
    node_namespaces = set(
        (await session.execute(sa.select(Node.namespace).distinct())).scalars(),
    )
    expected = {
        ns
        for ns in node_namespaces
        if (info := resolve_git_info_from_map(ns, ns_map))
        and info["is_default_branch"] is False
    }
    actual = set(
        (await session.execute(non_default_branch_namespaces())).scalars().all(),
    )
    assert actual == expected
    assert {ns for ns, default in EXPECTED.items() if not default} == actual


def test_default_branch_only_statement() -> None:
    """The planner filters on the shared SQL set, and only when asked to."""
    from strawberry.types.nodes import SelectedField

    root = SelectedField(
        name="findNodes",
        directives={},
        arguments={},
        selections=[
            SelectedField(name="name", directives={}, arguments={}, selections=[]),
        ],
    )
    plan = plan_page(mock.Mock(selected_fields=[root]), connection=False)
    filtered = str(
        plan.main_statement(limit=5, default_branch_only=True).compile(
            dialect=postgresql.dialect(),
        ),
    )
    assert "node.namespace NOT IN (SELECT branch.n" in filtered
    assert "WITH ns AS" in filtered
    assert "branch" not in str(plan.main_statement(limit=5).compile())
