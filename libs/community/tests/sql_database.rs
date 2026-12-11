//! `SQLDatabase` and the SQL tools on an in-memory SQLite database.

#![cfg(feature = "sql-database")]
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain_community::tools::SQLDatabaseToolkit;
use langchain_community::utilities::{SQLDatabase, SQLDatabaseOptions};
use langchain_core::language_models::FakeListChatModel;
use serde_json::json;

const SCHEMA: &str = r#"
CREATE TABLE "Artist" ("ArtistId" INTEGER NOT NULL, "Name" NVARCHAR(120), PRIMARY KEY ("ArtistId"));
CREATE TABLE "Album" ("AlbumId" INTEGER NOT NULL, "Title" NVARCHAR(160) NOT NULL,
  "ArtistId" INTEGER NOT NULL, PRIMARY KEY ("AlbumId"),
  FOREIGN KEY ("ArtistId") REFERENCES "Artist" ("ArtistId"));
CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT UNIQUE, price NUMERIC(10,2),
  active BOOLEAN DEFAULT 1, note);
CREATE INDEX idx_album_title ON "Album" ("Title");
INSERT INTO "Artist" VALUES (1, 'AC/DC');
INSERT INTO "Album" VALUES (1, 'For Those About To Rock We Salute You', 1);
INSERT INTO users VALUES (1, 'a@x.io', 9.5, 1, NULL);
"#;

async fn db(options: SQLDatabaseOptions) -> SQLDatabase {
    let connection = rusqlite::Connection::open_in_memory().unwrap();
    connection.execute_batch(SCHEMA).unwrap();
    SQLDatabase::from_sqlite(connection, options).await.unwrap()
}

#[tokio::test]
async fn describes_tables_like_sqlalchemy() {
    let db = db(SQLDatabaseOptions::default()).await;
    assert_eq!(db.dialect(), "sqlite");
    assert_eq!(db.get_usable_table_names(), ["Album", "Artist", "users"]);
    let info = db.get_table_info(Some(&["Album".to_owned(), "users".to_owned()])).await.unwrap();
    assert_eq!(
        info,
        "\nCREATE TABLE \"Album\" (\n\t\"AlbumId\" INTEGER NOT NULL, \n\t\"Title\" NVARCHAR(160) \
         NOT NULL, \n\t\"ArtistId\" INTEGER NOT NULL, \n\tPRIMARY KEY (\"AlbumId\"), \n\tFOREIGN \
         KEY(\"ArtistId\") REFERENCES \"Artist\" (\"ArtistId\")\n)\n\n/*\n3 rows from Album \
         table:\nAlbumId\tTitle\tArtistId\n1\tFor Those About To Rock We Salute You\t1\n*/\n\n\
         \nCREATE TABLE users (\n\tid INTEGER, \n\temail TEXT, \n\tprice NUMERIC(10, 2), \
         \n\tactive BOOLEAN DEFAULT 1, \n\tPRIMARY KEY (id), \n\tUNIQUE (email)\n)\n\n/*\n3 rows \
         from users table:\nid\temail\tprice\tactive\n1\ta@x.io\t9.50\tTrue\n*/"
    );
    let missing = db.get_table_info_no_throw(Some(&["nope".to_owned()])).await.unwrap();
    assert_eq!(missing, "Error: table_names {'nope'} not found in database");

    let indexed = SQLDatabaseOptions {
        sample_rows_in_table_info: 0,
        indexes_in_table_info: true,
        include_tables: vec!["Album".into()],
        ..SQLDatabaseOptions::default()
    };
    let info = crate::db(indexed).await.get_table_info(None).await.unwrap();
    assert!(
        info.ends_with(
            "\n)\n\n/*\nTable Indexes:\nName: idx_album_title, Unique: False, Columns: \
             ['Title']\n*/"
        ),
        "{info}"
    );
}

#[tokio::test]
async fn runs_queries_like_python() {
    let db =
        db(SQLDatabaseOptions { max_string_length: 20, ..SQLDatabaseOptions::default() }).await;
    assert_eq!(
        db.run_no_throw("SELECT \"AlbumId\", \"Title\" FROM \"Album\"").await.unwrap(),
        "[(1, 'For Those About...')]"
    );
    assert_eq!(db.run_no_throw("SELECT price, note FROM users").await.unwrap(), "[(9.5, None)]");
    assert_eq!(db.run_no_throw("SELECT 1").await.unwrap(), "[(1,)]");
    assert_eq!(db.run_no_throw("UPDATE users SET price = 2").await.unwrap(), "");
    assert_eq!(db.run_no_throw("SELECT * FROM users WHERE id = 9").await.unwrap(), "");
    assert_eq!(
        db.run("SELECT id, email FROM users", Default::default(), true).await.unwrap(),
        "[{'id': 1, 'email': 'a@x.io'}]"
    );
    assert_eq!(
        db.run_no_throw("SELECT * FROM nope").await.unwrap(),
        "Error: (sqlite3.OperationalError) no such table: nope\n[SQL: SELECT * FROM nope]\n\
         (Background on this error at: https://sqlalche.me/e/20/e3q8)"
    );
    let two = db.run_no_throw("SELECT 1; SELECT 2").await.unwrap();
    assert!(
        two.starts_with(
            "Error: (sqlite3.ProgrammingError) You can only execute one statement at a time."
        ),
        "{two}"
    );
    let unique = db.run_no_throw("INSERT INTO users (email) VALUES ('a@x.io')").await.unwrap();
    assert!(unique.starts_with("Error: (sqlite3.IntegrityError) UNIQUE constraint failed"));
}

#[tokio::test]
async fn options_are_checked() {
    let connection = rusqlite::Connection::open_in_memory().unwrap();
    connection.execute_batch(SCHEMA).unwrap();
    let options = SQLDatabaseOptions {
        include_tables: vec!["Album".into(), "Ghost".into()],
        ..SQLDatabaseOptions::default()
    };
    let error = SQLDatabase::from_sqlite(connection, options).await.unwrap_err();
    assert!(error.to_string().contains("include_tables {'Ghost'} not found in database"));
}

#[tokio::test]
async fn the_toolkit_has_python_s_tools() {
    let db = db(SQLDatabaseOptions::default()).await;
    let llm = Arc::new(FakeListChatModel::new(["SELECT 1"]));
    let toolkit = SQLDatabaseToolkit::new(db, llm);
    let tools = toolkit.get_tools();
    let names: Vec<&str> = tools.iter().map(|t| t.definition().name.as_str()).collect();
    assert_eq!(
        names,
        ["sql_db_query", "sql_db_schema", "sql_db_list_tables", "sql_db_query_checker"]
    );
    assert!(tools[1].definition().description.contains("by calling sql_db_list_tables first!"));
    assert_eq!(tools[2].call(json!({})).await.unwrap(), "Album, Artist, users");
    assert_eq!(tools[0].call(json!({"query": "SELECT 2"})).await.unwrap(), "[(2,)]");
    let schema = tools[1].call(json!({"table_names": "Artist, nope"})).await.unwrap();
    assert_eq!(schema, "Error: table_names {'nope'} not found in database");
    assert_eq!(tools[3].call(json!({"query": "SELECT 1"})).await.unwrap(), "SELECT 1");
}

#[tokio::test]
async fn reads_constraint_names_and_checks_from_the_ddl() {
    let connection = rusqlite::Connection::open_in_memory().unwrap();
    connection
        .execute_batch(
            "CREATE TABLE parent (id INTEGER PRIMARY KEY);
             CREATE TABLE child (id INTEGER, pid INTEGER, qty INTEGER CHECK (qty > 0),
               code TEXT UNIQUE,
               CONSTRAINT pk_child PRIMARY KEY (id),
               CONSTRAINT fk_p FOREIGN KEY (pid) REFERENCES parent (id) DEFERRABLE INITIALLY DEFERRED,
               CONSTRAINT ck_q CHECK (qty < 100));",
        )
        .unwrap();
    let options = SQLDatabaseOptions { sample_rows_in_table_info: 0, ..Default::default() };
    let db = SQLDatabase::from_sqlite(connection, options).await.unwrap();
    let info = db.get_table_info(Some(&["child".to_owned()])).await.unwrap();
    assert_eq!(
        info,
        "\nCREATE TABLE child (\n\tid INTEGER, \n\tpid INTEGER, \n\tqty INTEGER, \n\tcode TEXT, \
         \n\tCONSTRAINT pk_child PRIMARY KEY (id), \n\tCONSTRAINT fk_p FOREIGN KEY(pid) \
         REFERENCES parent (id) DEFERRABLE INITIALLY DEFERRED, \n\tUNIQUE (code), \n\t\
         CONSTRAINT ck_q CHECK (qty < 100), \n\tCHECK (qty > 0)\n)"
    );
}

#[tokio::test]
async fn shows_generated_columns_like_sqlalchemy() {
    let connection = rusqlite::Connection::open_in_memory().unwrap();
    connection
        .execute_batch(
            "CREATE TABLE g (a INTEGER NOT NULL,\n b INTEGER GENERATED ALWAYS AS (a * 2) STORED,\n \
             c INTEGER GENERATED ALWAYS AS (a + 1) VIRTUAL)",
        )
        .unwrap();
    let options = SQLDatabaseOptions { sample_rows_in_table_info: 0, ..Default::default() };
    let db = SQLDatabase::from_sqlite(connection, options).await.unwrap();
    assert_eq!(
        db.get_table_info(None).await.unwrap(),
        "\nCREATE TABLE g (\n\ta INTEGER NOT NULL, \n\tb INTEGER GENERATED ALWAYS AS (a * 2) \
         STORED, \n\tc INTEGER GENERATED ALWAYS AS (a + 1) VIRTUAL\n)"
    );
}
