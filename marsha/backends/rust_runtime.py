"""Native runtime templates for generated Rust CLI and HTTP projects."""

RUNTIME_MODULE = r'''
pub mod marsha_runtime {
    use serde::de::DeserializeOwned;
    use serde::Serialize;
    use serde_json::Value;
    use std::any::Any;
    use std::cell::Cell;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::Once;

    thread_local! {
        static IN_GENERATED_FUNCTION: Cell<bool> = Cell::new(false);
    }

    static INSTALL_PANIC_HOOK: Once = Once::new();

    #[derive(Clone, Copy, Debug)]
    pub struct Parameter {
        pub name: &'static str,
        pub type_name: &'static str,
        pub optional: bool,
    }

    #[derive(Clone, Debug)]
    pub struct Input {
        pub value: Value,
        pub raw: bool,
    }

    pub trait MarshaFunction: Send + Sync {
        fn name(&self) -> &'static str;
        fn parameters(&self) -> &'static [Parameter];
        fn invoke(&self, args: &[Input]) -> Result<Value, String>;
    }

    struct InvocationScope(bool);

    impl Drop for InvocationScope {
        fn drop(&mut self) {
            IN_GENERATED_FUNCTION.with(|active| active.set(self.0));
        }
    }

    pub fn invoke_generated<T>(function: impl FnOnce() -> T) -> Result<T, String> {
        INSTALL_PANIC_HOOK.call_once(|| {
            let previous_hook = std::panic::take_hook();
            std::panic::set_hook(Box::new(move |info| {
                if !IN_GENERATED_FUNCTION.with(Cell::get) {
                    previous_hook(info);
                }
            }));
        });

        let was_active = IN_GENERATED_FUNCTION.with(|active| active.replace(true));
        let _scope = InvocationScope(was_active);
        match catch_unwind(AssertUnwindSafe(function)) {
            Ok(result) => Ok(result),
            Err(payload) => Err(panic_message(payload.as_ref())),
        }
    }


    fn panic_message(payload: &(dyn Any + Send)) -> String {
        if let Some(message) = payload.downcast_ref::<String>() {
            message.clone()
        } else if let Some(message) = payload.downcast_ref::<&'static str>() {
            (*message).to_owned()
        } else {
            "function panicked".to_owned()
        }
    }

    pub fn deserialize<T: DeserializeOwned>(input: &Input, name: &str) -> Result<T, String> {
        if input.raw {
            return Err(format!("argument '{}' requires JSON type {}", name, std::any::type_name::<T>()));
        }
        serde_json::from_value(input.value.clone())
            .map_err(|error| format!("invalid value for '{}': {}", name, error))
    }

    pub fn raw_string(input: &Input, name: &str) -> Result<String, String> {
        input.value.as_str().map(str::to_owned).ok_or_else(|| {
            format!("argument '{}' requires a string", name)
        })
    }

    pub fn to_value<T: Serialize>(value: T) -> Result<Value, String> {
        serde_json::to_value(value).map_err(|error| error.to_string())
    }
}
'''


MAIN_TEMPLATE = r'''
use clap::{error::ErrorKind, Arg, ArgAction, Command};
use serde_json::{json, Value};
use std::fs;
use std::io::{self, Read};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

use __CRATE__::marsha_functions;
use __CRATE__::marsha_runtime::{Input, MarshaFunction};

fn count_bounds(function: &dyn MarshaFunction) -> (usize, usize) {
    let parameters = function.parameters();
    let minimum = parameters
        .iter()
        .rposition(|parameter| !parameter.optional)
        .map_or(0, |index| index + 1);
    (minimum, parameters.len())
}

fn check_count(function: &dyn MarshaFunction, count: usize) -> Result<(), String> {
    let (minimum, maximum) = count_bounds(function);
    if count < minimum || count > maximum {
        if minimum == maximum {
            return Err(format!("expected {} arguments, got {}", maximum, count));
        }
        return Err(format!(
            "expected between {} and {} arguments, got {}",
            minimum, maximum, count
        ));
    }
    Ok(())
}

fn invoke(function: &dyn MarshaFunction, inputs: &[Input]) -> Result<Value, String> {
    check_count(function, inputs.len())?;
    function.invoke(inputs)
}

fn stream_input(text: String, force_json: bool, force_text: bool) -> Result<(Vec<Input>, bool), String> {
    if force_text {
        return Ok((vec![Input { value: Value::String(text), raw: true }], false));
    }
    match serde_json::from_str::<Value>(&text) {
        Ok(value) => Ok((vec![Input { value, raw: false }], true)),
        Err(_) if force_json => Err("Invalid JSON provided".to_owned()),
        Err(_) => Ok((vec![Input { value: Value::String(text), raw: true }], false)),
    }
}

fn positional_inputs(
    values: &[String],
    force_json: bool,
    force_text: bool,
) -> Result<(Vec<Input>, bool), String> {
    let mut parsed_any = false;
    let inputs = values
        .iter()
        .map(|text| {
            if force_text {
                return Ok(Input { value: Value::String(text.clone()), raw: true });
            }
            match serde_json::from_str::<Value>(text) {
                Ok(value) => {
                    parsed_any = true;
                    Ok(Input { value, raw: false })
                }
                Err(_) if force_json => Err("Invalid JSON provided".to_owned()),
                Err(_) => Ok(Input { value: Value::String(text.clone()), raw: true }),
            }
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok((inputs, parsed_any))
}

fn compact_json(value: &Value) -> Result<String, String> {
    serde_json::to_string(value).map_err(|error| error.to_string())
}

fn text_result(value: &Value) -> Result<String, String> {
    match value {
        Value::String(text) => Ok(text.clone()),
        _ => compact_json(value),
    }
}

fn function_by_name<'a>(
    functions: &'a [Box<dyn MarshaFunction>],
    name: &str,
) -> Option<&'a dyn MarshaFunction> {
    functions
        .iter()
        .find(|function| function.name() == name)
        .map(Box::as_ref)
}

#[derive(Debug)]
struct Cli {
    func: String,
    force_json: bool,
    force_text: bool,
    stdin: bool,
    infile: Option<String>,
    outfile: Option<String>,
    serve: Option<u16>,
    positionals: Vec<String>,
}

fn parse_cli(function_names: &[&'static str]) -> Cli {
    let command = Command::new("generated")
        .arg(
            Arg::new("func")
                .short('c')
                .long("func")
                .value_name("FUNCTION")
                .default_value(function_names.last().copied().unwrap_or("")),
        )
        .arg(Arg::new("force-json").short('j').long("force-json").action(ArgAction::SetTrue))
        .arg(Arg::new("force-text").short('t').long("force-text").action(ArgAction::SetTrue))
        .arg(Arg::new("stdin").short('i').long("stdin").action(ArgAction::SetTrue))
        .arg(Arg::new("infile").short('f').long("infile").value_name("PATH"))
        .arg(Arg::new("outfile").short('o').long("outfile").value_name("PATH"))
        .arg(
            Arg::new("serve")
                .short('s')
                .long("serve")
                .value_name("PORT")
                .value_parser(clap::value_parser!(u16)),
        )
        .arg(Arg::new("params").num_args(0..).action(ArgAction::Append));
    let matches = command.get_matches();
    Cli {
        func: matches.get_one::<String>("func").cloned().unwrap_or_default(),
        force_json: matches.get_flag("force-json"),
        force_text: matches.get_flag("force-text"),
        stdin: matches.get_flag("stdin"),
        infile: matches.get_one::<String>("infile").cloned(),
        outfile: matches.get_one::<String>("outfile").cloned(),
        serve: matches.get_one::<u16>("serve").copied(),
        positionals: matches
            .get_many::<String>("params")
            .map(|items| items.cloned().collect())
            .unwrap_or_default(),
    }
}

fn report_invalid_function(function_names: &[&str], function: &str) -> ! {
    let message = format!(
        "invalid value '{}' for '--func <FUNCTION>' (possible values: {})",
        function,
        function_names.join(", ")
    );
    let _ = Command::new("generated")
        .error(ErrorKind::InvalidValue, message)
        .print();
    std::process::exit(1);
}

fn read_stdin() -> Result<String, String> {
    let mut text = String::new();
    io::stdin()
        .read_to_string(&mut text)
        .map_err(|error| error.to_string())?;
    Ok(text)
}

fn run_cli(functions: &[Box<dyn MarshaFunction>], cli: Cli) -> Result<(), String> {
    let selected = function_by_name(functions, &cli.func)
        .ok_or_else(|| format!("unknown function '{}'", cli.func))?;
    let force_json = cli.force_json;
    let force_text = cli.force_text && !force_json;
    let (inputs, json_output) = if cli.stdin {
        let (inputs, parsed) = stream_input(read_stdin()?, force_json, force_text)?;
        (inputs, force_json || (!force_text && parsed))
    } else if let Some(path) = cli.infile {
        let text = fs::read_to_string(path).map_err(|error| error.to_string())?;
        let (inputs, parsed) = stream_input(text, force_json, force_text)?;
        (inputs, force_json || (!force_text && parsed))
    } else {
        let (inputs, parsed) = positional_inputs(&cli.positionals, force_json, force_text)?;
        (inputs, force_json || (!force_text && parsed))
    };
    let result = invoke(selected, &inputs)?;
    let output = if json_output {
        compact_json(&result)?
    } else {
        text_result(&result)?
    };
    if let Some(path) = cli.outfile {
        fs::write(path, output).map_err(|error| error.to_string())?;
    } else {
        print!("{}", output);
    }
    Ok(())
}

fn header(name: &str, value: &str) -> Header {
    Header::from_bytes(name.as_bytes(), value.as_bytes()).expect("valid response header")
}

fn respond(request: Request, status: u16, content_type: &str, body: String) {
    let response = Response::from_string(body)
        .with_status_code(StatusCode(status))
        .with_header(header("Content-Type", content_type));
    let _ = request.respond(response);
}

fn error_json(message: &str) -> String {
    json!({ "error": message }).to_string()
}

fn handle_request(mut request: Request, functions: &[Box<dyn MarshaFunction>]) {
    let path = request.url().split('?').next().unwrap_or("").to_owned();
    let name = path.strip_prefix('/').unwrap_or("").to_owned();
    let content_type = request
        .headers()
        .iter()
        .find(|item| item.field.equiv("Content-Type"))
        .map(|item| item.value.as_str())
        .unwrap_or("")
        .to_owned();
    let is_json = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .eq_ignore_ascii_case("application/json");
    let Some(function) = function_by_name(functions, &name) else {
        if *request.method() == Method::Post && !is_json {
            respond(request, 404, "text/plain; charset=utf-8", "Not found".to_owned());
        } else {
            respond(request, 404, "application/json; charset=utf-8", error_json("Not found"));
        }
        return;
    };
    if *request.method() == Method::Get {
        if !function.parameters().is_empty() {
            respond(
                request,
                400,
                "application/json; charset=utf-8",
                error_json("GET requires a zero-argument function"),
            );
            return;
        }
        match invoke(function, &[]) {
            Ok(value) => respond(
                request,
                200,
                "application/json; charset=utf-8",
                compact_json(&value).unwrap_or_else(|_| "null".to_owned()),
            ),
            Err(error) => respond(
                request,
                400,
                "application/json; charset=utf-8",
                error_json(&error),
            ),
        }
        return;
    }
    if *request.method() != Method::Post {
        respond(request, 404, "application/json; charset=utf-8", error_json("Not found"));
        return;
    }

    let mut bytes = Vec::new();
    if request.as_reader().read_to_end(&mut bytes).is_err() {
        let message = "Could not read request body";
        if is_json {
            respond(request, 400, "application/json; charset=utf-8", error_json(message));
        } else {
            respond(request, 400, "text/plain; charset=utf-8", message.to_owned());
        }
        return;
    }

    let inputs = if is_json {
        match std::str::from_utf8(&bytes)
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(text).ok())
        {
            Some(Value::Array(values)) => values
                .into_iter()
                .map(|value| Input { value, raw: false })
                .collect(),
            Some(value) => vec![Input { value, raw: false }],
            None => {
                respond(
                    request,
                    400,
                    "application/json; charset=utf-8",
                    error_json("Invalid JSON provided"),
                );
                return;
            }
        }
    } else {
        match std::str::from_utf8(&bytes) {
            Ok(text) => vec![Input { value: Value::String(text.to_owned()), raw: true }],
            Err(_) => {
                use base64::Engine;
                let encoded = base64::engine::general_purpose::STANDARD.encode(&bytes);
                respond(
                    request,
                    400,
                    "text/plain; charset=utf-8",
                    format!("Invalid UTF-8 request body (base64: {})", encoded),
                );
                return;
            }
        }
    };

    match invoke(function, &inputs) {
        Ok(value) if is_json => respond(
            request,
            200,
            "application/json; charset=utf-8",
            compact_json(&value).unwrap_or_else(|_| "null".to_owned()),
        ),
        Ok(value) => respond(
            request,
            200,
            "text/plain; charset=utf-8",
            text_result(&value).unwrap_or_else(|_| "null".to_owned()),
        ),
        Err(error) if is_json => respond(
            request,
            400,
            "application/json; charset=utf-8",
            error_json(&error),
        ),
        Err(error) => respond(request, 400, "text/plain; charset=utf-8", error),
    }
}

fn run_server(port: u16, functions: &[Box<dyn MarshaFunction>]) -> Result<(), String> {
    let server = Server::http(("0.0.0.0", port)).map_err(|error| error.to_string())?;
    for request in server.incoming_requests() {
        handle_request(request, functions);
    }
    Ok(())
}

fn main() {
    let functions = marsha_functions();
    let names: Vec<&'static str> = functions
        .iter()
        .map(|function| function.name())
        .collect();
    let cli = parse_cli(&names);
    if let Some(port) = cli.serve {
        if let Err(error) = run_server(port, &functions) {
            eprintln!("error: {}", error);
            std::process::exit(1);
        }
        return;
    }
    if !names.contains(&cli.func.as_str()) {
        report_invalid_function(&names, &cli.func);
    }
    if let Err(error) = run_cli(&functions, cli) {
        eprintln!("error: {}", error);
        std::process::exit(1);
    }
}
'''


def render_rust_main(crate_name: str) -> str:
    """Render the native executable, importing its library by normalized crate name."""
    crate = crate_name.replace("-", "_")
    return MAIN_TEMPLATE.replace("__CRATE__", crate)
