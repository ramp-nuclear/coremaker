.. _tree-data-model:

The Tree Data Model
===================

The :class:`~coremaker.tree.Tree` is the central data structure in this package.
Every reactor element — a fuel pin, a fuel assembly, the full core — is
ultimately represented as a Tree of :class:`~coremaker.tree.Node` objects.
Understanding what a Tree is and how nodes relate to one another is essential
before writing any element model.

Nodes
-----

A **Node** is the atom of a Tree.
It represents one identifiable region of an element — a cladding tube, a fuel
pellet, the water filling a channel.
Every node carries three pieces of information:

- **geometry** — the 3D shape that bounds the region (a cylinder, a box, etc.)
- **transform** — a translation and/or rotation relative to the node's *parent*,
  describing where the region sits
- **mixture** — the homogeneous material that fills the region
  (required for leaf nodes; explained further below)

The transform is always relative to the immediate parent.
The :class:`~coremaker.core.Core` accumulates transforms up the tree to find a
node's absolute position in the core frame.

Trees and Relationships
-----------------------

A **Tree** is a directed graph of nodes connected by one of three relationship
types.
Each relationship describes a *different physical meaning* of how a child
region relates to its parent.

.. _childtype-inclusive:

Inclusive children
~~~~~~~~~~~~~~~~~~

An inclusive child means the parent is *made up of* its children.
The children partition the parent's volume.

The canonical use case is burnup sub-meshing: a homogeneous fuel meat is split
into smaller XYZ chunks so each chunk can track its own isotopic evolution
independently.
The original meat node is the parent; each chunk is an inclusive child.

.. mermaid::

   flowchart TD
       Meat["Fuel Meat (parent)"] -->|inclusive| C1["Chunk 1"]
       Meat -->|inclusive| C2["Chunk 2"]
       Meat -->|inclusive| C3["Chunk 3"]

**Key property:** a node with inclusive children has *no mixture of its own* —
its material content is entirely defined by its children.

.. _childtype-exclusive:

Exclusive children
~~~~~~~~~~~~~~~~~~

An exclusive child is a physically distinct object that sits *inside* the
parent's region.
The parent still has its own material, but that material only occupies the
space the child does not.

The canonical use case is cladding and fuel: the cladding occupies a hollow
cylinder of aluminium.
Inside it sits the uranium fuel meat.
The cladding is the parent; the fuel meat is an exclusive child.

.. mermaid::

   flowchart TD
       Clad["Aluminium Cladding (parent, has mixture)"]
       Clad -->|exclusive| Fuel["Uranium Fuel (child, has mixture)"]

**Key property:** both parent and child carry their own mixtures.
Downstream tools interpret this as the parent's material filling *everywhere
except* where the child's geometry sits.

Exclusive children are also used at the core level for the pool water: the pool
is a water node, and the grid lattice and control rods are exclusive children
that displace the water.

.. _childtype-external-exclusive:

Externally exclusive children
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An externally exclusive child is like an exclusive child, but it does not have
to lie geometrically within its parent's region, and it is *not encapsulated* by the
parent — it moves independently.

This is an advanced, rarely-needed concept.
The motivating example is a retractable irradiation channel in a research
reactor: the channel can slide into a known chunk of water.
We want the water model to reflect that the channel displaces the water wherever
it sits, but moving the water node should not drag the channel along, nor
should their transforms be coupled.
The channel is an externally exclusive child of the water chunk.

.. mermaid::

   flowchart TD
       Water["Water Chunk (parent, has mixture)"]
       Water -->|external exclusive| Channel["Irradiation Channel (independent, has mixture)"]

**When to use this:** only when two independently-moving objects share a
spatial relationship that is not encapsulation.
If you find yourself reaching for external exclusions, consider first whether
a simpler exclusive or inclusive relationship models the physics adequately.
External exclusions void volume computations and require extra care in adapters.

The Legality Rule
-----------------

A Tree is **legal** when every node satisfies exactly one of:

1. It has a mixture and **no** inclusive children, *or*
2. It has inclusive children and **no** mixture.

This XOR constraint captures the physics: either a region is homogeneous and
has a single material, or it is entirely described by its children.
A node cannot be both.

Nodes with *exclusive* children still have their own mixture — the mixture
fills the volume minus the holes carved out by the exclusive children.

Path Addressing
---------------

Every node in a Tree is addressed by a :class:`~pathlib.PurePath`.
The path encodes the ancestry of the node: ``PurePath("clad/fuel")`` means
the node named ``fuel`` that is a child of the node named ``clad``.

Paths in a :class:`~coremaker.core.Core` have one more prefix layer.
Nodes that belong to the core's own tree are prefixed with
:data:`~coremaker.core.TREE_NAME` (``CoreTree``).
Nodes that live inside a grid site are prefixed with the site name (``A1``,
``B3``, etc.).

::

    # Core tree node: pool → control rod
    TREE_NAME / "pool" / "north_rod"       # → CoreTree/pool/north_rod

    # Grid site node: site A1 → clad → fuel
    PurePath("A1/coolant/clad/fuel")   # → A1/coolant/clad/fuel

Summary
-------

+---------------------------+----------------------------------+----------------------------------+
| Relationship type         | Physical meaning                 | Mixture rules                    |
+===========================+==================================+==================================+
| **Inclusive**             | Parent is made of its children   | Children have mixtures;          |
|                           | (partition)                      | parent does **not**              |
+---------------------------+----------------------------------+----------------------------------+
| **Exclusive**             | Child is carved out of parent    | Both parent and child have       |
|                           | (subtraction)                    | mixtures                         |
+---------------------------+----------------------------------+----------------------------------+
| **External exclusive**    | Child displaces parent but moves | Both parent and child have       |
|                           | independently                    | mixtures; use sparingly          |
+---------------------------+----------------------------------+----------------------------------+

For worked examples of Trees in action, see the
:doc:`Element Examples <Element Examples>` and :doc:`Core Examples <Core Examples>` notebooks.
